#!/usr/bin/env python3
"""P3 learnability smoke: overfit one real 14B teacher sample.

The experiment:

1. Loads DreamZero-DROID 14B.
2. Runs one causal teacher inference on a dummy DROID observation.
3. Captures the last full-block ``vl_embs`` [1, 1760, 5120].
4. Uses the teacher's normalized ``action_pred`` [1, 24, 32] as target.
5. Jointly trains WorldTokenizer + FastCerebellum on that fixed sample.

The same random seed is restored before every forward, fixing flow noise,
timestep, and dropout masks. A falling loss therefore tests optimization /
gradient wiring rather than averaging stochastic losses.

This is NOT a policy-quality experiment: the observation is synthetic and the
teacher target is a single prediction.
"""

from __future__ import annotations

import torch._dynamo

torch._dynamo.config.disable = True

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tianshou.data import Batch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastCerebellumConfig,
    WorldTokenizerConfig,
    build_fast_cerebellum,
    build_world_tokenizer,
    find_dit,
)
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy, unsqueeze_dict_values


VIDEO_KEYS = [
    "video.exterior_image_1_left",
    "video.exterior_image_2_left",
    "video.wrist_image_left",
]


def _build_dummy_obs(height: int, width: int, prompt: str) -> dict:
    rng = np.random.default_rng(0)
    obs = {
        key: rng.integers(0, 256, size=(1, height, width, 3), dtype=np.uint8)
        for key in VIDEO_KEYS
    }
    obs["state.joint_position"] = np.zeros((1, 7), dtype=np.float64)
    obs["state.gripper_position"] = np.zeros((1, 1), dtype=np.float64)
    obs["annotation.language.action_text"] = prompt
    return obs


def _teacher_sample(
    policy: GrootSimPolicy,
    obs: dict,
    *,
    target_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return detached ``(vl_embs, normalized_action, normalized_state)``."""
    batch = Batch(obs=obs)
    if not policy._check_state_is_batched(batch.obs):
        batch.obs = unsqueeze_dict_values(batch.obs)
    batch = policy.apply(batch)
    normalized_input = batch.normalized_obs
    if isinstance(normalized_input, Batch):
        normalized_input = normalized_input.__getstate__()

    for key, value in normalized_input.items():
        if torch.is_tensor(value) and value.dtype == torch.float32 and policy.eval_bf16:
            normalized_input[key] = value.to(dtype=torch.bfloat16)

    captured: dict[str, torch.Tensor | None] = {"vl": None}

    def _hook(_module, args_):
        x = args_[0] if args_ else None
        if isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[1] == target_seq_len:
            # Keep the final denoising step and own its storage after the forward.
            captured["vl"] = x.detach().clone()

    handle = find_dit(policy).head.register_forward_pre_hook(_hook)
    try:
        with torch.inference_mode():
            model_pred = policy.trained_model.lazy_joint_video_action_causal(normalized_input)
    finally:
        handle.remove()

    vl_embs = captured["vl"]
    if vl_embs is None:
        raise RuntimeError(f"no vl_embs with seq_len={target_seq_len} captured")

    actions = model_pred["action_pred"].detach()
    state = normalized_input["state"]
    if not torch.is_tensor(state):
        state = torch.as_tensor(state)
    if state.ndim == 2:
        state = state.unsqueeze(1)
    elif state.ndim == 3 and state.shape[1] != 1:
        state = state[:, -1:, :]
    state = state.detach().to(device=vl_embs.device, dtype=vl_embs.dtype)
    actions = actions.to(device=vl_embs.device, dtype=vl_embs.dtype)

    if vl_embs.shape != (1, target_seq_len, 5120):
        raise AssertionError(f"unexpected vl_embs shape: {tuple(vl_embs.shape)}")
    if actions.shape != (1, 24, 32):
        raise AssertionError(f"unexpected teacher action shape: {tuple(actions.shape)}")
    if state.shape != (1, 1, 64):
        raise AssertionError(f"unexpected state shape: {tuple(state.shape)}")
    return vl_embs, actions, state


def _grad_norm(module: torch.nn.Module) -> float:
    total = 0.0
    for param in module.parameters():
        if param.grad is not None:
            total += float(param.grad.detach().float().square().sum())
    return total**0.5


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./checkpoints/DreamZero-DROID")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--height", type=int, default=180)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--prompt", default="pick up the object")
    parser.add_argument("--steps", type=int, default=50, help="optimizer steps")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--target-seq-len", type=int, default=1760)
    parser.add_argument(
        "--mask-real-dims-only",
        action="store_true",
        help="mask padded action dimensions 8:32 (default distills all teacher outputs)",
    )
    args = parser.parse_args()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29503")
        dist.init_process_group(backend="gloo", world_size=1, rank=0)

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This real-14B experiment requires CUDA")

    print(f"Loading DreamZero-DROID teacher from {args.model_path} ...", flush=True)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag.OXE_DROID,
        model_path=args.model_path,
        device=args.device,
    )
    policy.trained_model.requires_grad_(False)
    policy.trained_model.eval()
    print("Teacher loaded; extracting one normalized sample ...", flush=True)

    obs = _build_dummy_obs(args.height, args.width, args.prompt)
    vl_embs, teacher_actions, state = _teacher_sample(
        policy, obs, target_seq_len=args.target_seq_len
    )
    print(
        f"sample vl={tuple(vl_embs.shape)} {vl_embs.dtype}; "
        f"action={tuple(teacher_actions.shape)}; state={tuple(state.shape)}",
        flush=True,
    )
    print(
        f"teacher action stats: min={teacher_actions.float().min().item():.3f} "
        f"max={teacher_actions.float().max().item():.3f} "
        f"mean={teacher_actions.float().mean().item():.3f}",
        flush=True,
    )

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
    tokenizer.train()
    cerebellum.train()

    action_mask = torch.ones_like(teacher_actions)
    if args.mask_real_dims_only:
        action_mask[..., 8:] = 0

    optimizer = torch.optim.AdamW(
        list(tokenizer.parameters()) + list(cerebellum.parameters()),
        lr=args.lr,
        weight_decay=0.0,
    )

    losses: list[float] = []
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"Training tokenizer+cerebellum for {args.steps} steps "
        f"(lr={args.lr:g}, deterministic flow noise/dropout) ...",
        flush=True,
    )
    for step in range(args.steps):
        # Reuse exactly the same flow target and dropout masks every step.
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        optimizer.zero_grad(set_to_none=True)
        world_tokens = tokenizer([vl_embs], has_sink=True)
        loss = cerebellum(
            world_tokens,
            teacher_actions,
            action_mask,
            state,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {loss.item()}")
        loss.backward()

        tok_grad = _grad_norm(tokenizer)
        cere_grad = _grad_norm(cerebellum)
        if step == 0:
            if tok_grad <= 0 or cere_grad <= 0:
                raise RuntimeError(
                    f"missing gradient: tokenizer={tok_grad}, cerebellum={cere_grad}"
                )

        torch.nn.utils.clip_grad_norm_(
            list(tokenizer.parameters()) + list(cerebellum.parameters()), 1.0
        )
        optimizer.step()
        loss_value = float(loss.detach())
        losses.append(loss_value)

        if step == 0 or (step + 1) % args.log_every == 0 or step + 1 == args.steps:
            print(
                f"  step={step + 1:03d}/{args.steps} loss={loss_value:.6f} "
                f"grad(tok={tok_grad:.3e}, cere={cere_grad:.3e})",
                flush=True,
            )

    elapsed = time.perf_counter() - start
    initial = losses[0]
    final = losses[-1]
    best = min(losses)
    reduction = (initial - final) / max(abs(initial), 1e-12) * 100.0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

    # Re-evaluate with the same seed after the final optimizer update.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    with torch.no_grad():
        final_eval = float(
            cerebellum(
                tokenizer([vl_embs], has_sink=True),
                teacher_actions,
                action_mask,
                state,
            )
        )

    print("\n================ one-sample overfit ================")
    print(f"  initial loss:      {initial:.6f}")
    print(f"  final train loss:  {final:.6f}")
    print(f"  final eval loss:   {final_eval:.6f}")
    print(f"  best loss:         {best:.6f}")
    print(f"  reduction:         {reduction:.2f}%")
    print(f"  elapsed:           {elapsed:.1f}s ({elapsed / args.steps:.3f}s/step)")
    print(f"  peak CUDA alloc:   {peak_gb:.2f} GiB (includes resident 14B teacher)")

    if final_eval >= initial * 0.8:
        raise RuntimeError(
            "learnability smoke failed: final loss did not improve by at least 20%"
        )
    print("PASS: real vl_embs → QFormer → cerebellum is jointly learnable on one sample.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
