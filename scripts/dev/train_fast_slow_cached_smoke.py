#!/usr/bin/env python3
"""Train QFormer + FastCerebellum from an offline cache (no 14B teacher).

This validates the full P3 split:

    expensive teacher/cache generation (once) → cheap repeated student training

It overfits one cached rolling window, writes a safetensors checkpoint, reloads
fresh modules, and verifies the deterministic loss round-trip.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastCerebellumConfig,
    FastSlowOfflineCache,
    WorldTokenizerConfig,
    build_fast_cerebellum,
    build_world_tokenizer,
)


def _build_student(device: torch.device):
    tokenizer = build_world_tokenizer(
        WorldTokenizerConfig(
            world_dim=5120,
            num_query_tokens=32,
            num_layers=2,
            max_blocks=9,
        )
    ).to(device=device, dtype=torch.bfloat16)
    cerebellum = build_fast_cerebellum(
        FastCerebellumConfig(
            action_model_type="DiT-B",
            action_dim=32,
            state_dim=64,
            action_horizon=24,
            num_inference_timesteps=4,
        )
    ).to(device=device, dtype=torch.bfloat16)
    return tokenizer, cerebellum


def _fixed_loss(tokenizer, cerebellum, blocks, target, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    world_tokens = tokenizer(blocks, has_sink=True)
    return cerebellum(
        world_tokens,
        target["teacher_actions"],
        target["action_mask"],
        target["state"],
    )


def _save_checkpoint_atomic(path: Path, tokenizer, cerebellum, metadata: dict[str, str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {
        **{
            f"tokenizer.{key}": value.detach().cpu().contiguous()
            for key, value in tokenizer.state_dict().items()
        },
        **{
            f"cerebellum.{key}": value.detach().cpu().contiguous()
            for key, value in cerebellum.state_dict().items()
        },
    }
    tmp = path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, path)


def _load_checkpoint(path: Path, tokenizer, cerebellum, device: torch.device):
    tensors = load_file(str(path), device=str(device))
    tokenizer_state = {
        key.removeprefix("tokenizer."): value
        for key, value in tensors.items()
        if key.startswith("tokenizer.")
    }
    cerebellum_state = {
        key.removeprefix("cerebellum."): value
        for key, value in tensors.items()
        if key.startswith("cerebellum.")
    }
    tokenizer.load_state_dict(tokenizer_state, strict=True)
    cerebellum.load_state_dict(cerebellum_state, strict=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument(
        "--checkpoint-path",
        default="./data/fast_slow_student_smoke.safetensors",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample-index", type=int, default=-1)
    parser.add_argument("--max-blocks", type=int, default=9)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("cached training smoke currently requires CUDA")

    cache = FastSlowOfflineCache(args.cache_dir)
    if not len(cache):
        raise RuntimeError(f"cache is empty: {args.cache_dir}")
    index = args.sample_index if args.sample_index >= 0 else len(cache) - 1
    blocks, target = cache.load_window(
        index,
        max_blocks=args.max_blocks,
        keep_first_block=True,
        device=device,
    )
    print(
        f"Loaded cache samples={len(cache)} index={index} window_blocks={len(blocks)} "
        f"block_shapes={[tuple(x.shape) for x in blocks]}",
        flush=True,
    )
    print(
        f"target action={tuple(target['teacher_actions'].shape)} "
        f"state={tuple(target['state'].shape)} "
        f"mask_true={int(target['action_mask'].sum())}",
        flush=True,
    )

    tokenizer, cerebellum = _build_student(device)
    tokenizer.train()
    cerebellum.train()
    params = list(tokenizer.parameters()) + list(cerebellum.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    losses: list[float] = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = _fixed_loss(
            tokenizer, cerebellum, blocks, target, seed=args.seed
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        value = float(loss.detach())
        losses.append(value)
        if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            print(f"  step={step + 1:03d}/{args.steps} loss={value:.6f}", flush=True)

    elapsed = time.perf_counter() - start
    # Keep train mode for the deterministic learnability metric. This matches
    # the optimization distribution, including a fixed dropout mask.
    with torch.no_grad():
        fixed_train_loss = float(
            _fixed_loss(tokenizer, cerebellum, blocks, target, seed=args.seed)
        )
    tokenizer.eval()
    cerebellum.eval()
    with torch.no_grad():
        eval_mode_loss = float(
            _fixed_loss(tokenizer, cerebellum, blocks, target, seed=args.seed)
        )

    checkpoint_path = Path(args.checkpoint_path).resolve()
    _save_checkpoint_atomic(
        checkpoint_path,
        tokenizer,
        cerebellum,
        metadata={
            "format": "fast_slow_wam_student",
            "schema_version": "1",
            "cache_dir": str(Path(args.cache_dir).resolve()),
            "steps": str(args.steps),
            "sample_index": str(index),
            "max_blocks": str(args.max_blocks),
        },
    )
    checkpoint_mb = checkpoint_path.stat().st_size / (1024**2)

    # Release optimizer states and old modules before the round-trip reload.
    del optimizer, params, tokenizer, cerebellum
    torch.cuda.empty_cache()
    reloaded_tokenizer, reloaded_cerebellum = _build_student(device)
    _load_checkpoint(
        checkpoint_path, reloaded_tokenizer, reloaded_cerebellum, device
    )
    reloaded_tokenizer.train()
    reloaded_cerebellum.train()
    with torch.no_grad():
        reloaded_fixed_train_loss = float(
            _fixed_loss(
                reloaded_tokenizer,
                reloaded_cerebellum,
                blocks,
                target,
                seed=args.seed,
            )
        )
    reloaded_tokenizer.eval()
    reloaded_cerebellum.eval()
    with torch.no_grad():
        reloaded_eval_mode_loss = float(
            _fixed_loss(
                reloaded_tokenizer,
                reloaded_cerebellum,
                blocks,
                target,
                seed=args.seed,
            )
        )

    initial = losses[0]
    reduction = (initial - fixed_train_loss) / max(abs(initial), 1e-12) * 100.0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    print("\n================ cached student smoke ================")
    print(f"  initial loss:       {initial:.6f}")
    print(f"  fixed-train loss:   {fixed_train_loss:.6f}")
    print(f"  eval-mode loss:     {eval_mode_loss:.6f}")
    print(f"  reloaded fixed:     {reloaded_fixed_train_loss:.6f}")
    print(f"  reloaded eval:      {reloaded_eval_mode_loss:.6f}")
    print(f"  reduction:          {reduction:.2f}%")
    print(f"  elapsed:            {elapsed:.2f}s ({elapsed / args.steps:.3f}s/step)")
    print(f"  peak CUDA alloc:    {peak_gb:.2f} GiB")
    print(f"  checkpoint:         {checkpoint_path} ({checkpoint_mb:.1f} MiB)")

    if fixed_train_loss >= initial * 0.8:
        raise RuntimeError("cached learnability smoke failed: <20% loss reduction")
    if (
        abs(fixed_train_loss - reloaded_fixed_train_loss) > 1e-5
        or abs(eval_mode_loss - reloaded_eval_mode_loss) > 1e-5
    ):
        raise RuntimeError(
            "checkpoint round-trip mismatch: "
            f"fixed {fixed_train_loss} vs {reloaded_fixed_train_loss}, "
            f"eval {eval_mode_loss} vs {reloaded_eval_mode_loss}"
        )
    print("PASS: cached training works without 14B and checkpoint round-trip is exact.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
