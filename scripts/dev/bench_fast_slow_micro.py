#!/usr/bin/env python3
"""P4-pre microbench for Fast-Slow WAM (§7.3).

Measures component-level latency / peak CUDA memory for:
  1. WorldTokenizer (QFormer) alone across max_blocks × K
  2. FastCerebellum alone across flow-matching steps
  3. QFormer → cerebellum serial pipeline

Does NOT load the 14B brain (see verify_vl_embs_droid.py / a follow-up for that).
Random weights are fine here — we only care about shape-correct forward cost.

Run (RLinf .venv recommended on Blackwell):

    python scripts/dev/bench_fast_slow_micro.py --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Callable, List, Sequence

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastCerebellumConfig,
    WorldTokenizerConfig,
    build_fast_cerebellum,
    build_world_tokenizer,
)

D = 5120
L = 1760  # tokens per DreamZero image block (2 * frame_seqlen)


@dataclass
class Stats:
    name: str
    ms_p50: float
    ms_p95: float
    ms_mean: float
    peak_mem_mb: float
    extra: str = ""


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _bench(
    name: str,
    fn: Callable[[], None],
    *,
    warmup: int,
    repeats: int,
    device: torch.device,
    extra: str = "",
) -> Stats:
    # Warmup (exclude compile / allocator churn).
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    times_ms: List[float] = []
    if device.type == "cuda":
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        for _ in range(repeats):
            starter.record()
            fn()
            ender.record()
            ender.synchronize()
            times_ms.append(starter.elapsed_time(ender))
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        import time

        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_mb = 0.0

    times_ms.sort()
    return Stats(
        name=name,
        ms_p50=_percentile(times_ms, 50),
        ms_p95=_percentile(times_ms, 95),
        ms_mean=sum(times_ms) / len(times_ms),
        peak_mem_mb=peak_mb,
        extra=extra,
    )


def _make_blocks(n_blocks: int, device, dtype) -> List[torch.Tensor]:
    # Contiguous random blocks matching real vl_embs layout.
    return [torch.randn(1, L, D, device=device, dtype=dtype) for _ in range(n_blocks)]


def bench_qformer(device, dtype, warmup, repeats) -> List[Stats]:
    results: List[Stats] = []
    for k in (16, 32, 64):
        for n_blocks in (1, 3, 5, 9):
            tok = build_world_tokenizer(
                WorldTokenizerConfig(world_dim=D, num_query_tokens=k, max_blocks=9)
            ).to(device=device, dtype=dtype)
            tok.eval()
            blocks = _make_blocks(n_blocks, device, dtype)

            def run(tok=tok, blocks=blocks):
                with torch.inference_mode():
                    _ = tok(blocks, has_sink=True)

            # Touch once so params are allocated before peak reset.
            run()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            stats = _bench(
                f"qformer K={k} blocks={n_blocks}",
                run,
                warmup=warmup,
                repeats=repeats,
                device=device,
                extra=f"tokens={n_blocks * L}",
            )
            results.append(stats)
            print(
                f"[QFormer] K={k:>2} blocks={n_blocks} tokens={n_blocks * L:<5} "
                f"p50={stats.ms_p50:7.2f}ms p95={stats.ms_p95:7.2f}ms "
                f"peak={stats.peak_mem_mb:8.1f}MB",
                flush=True,
            )
            del tok
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def bench_cerebellum(device, dtype, warmup, repeats) -> List[Stats]:
    results: List[Stats] = []
    k = 32
    for steps in (2, 4, 8):
        cere = build_fast_cerebellum(
            FastCerebellumConfig(
                action_model_type="DiT-B",
                action_dim=32,
                state_dim=64,
                action_horizon=24,
                num_inference_timesteps=steps,
            )
        ).to(device=device, dtype=dtype)
        cere.eval()
        world = torch.randn(1, k, D, device=device, dtype=dtype)
        state = torch.randn(1, 1, 64, device=device, dtype=dtype)

        def run(cere=cere, world=world, state=state):
            with torch.inference_mode():
                _ = cere.predict_action(world, state)

        run()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        stats = _bench(
            f"cerebellum steps={steps}",
            run,
            warmup=warmup,
            repeats=repeats,
            device=device,
            extra=f"K={k}",
        )
        results.append(stats)
        print(
            f"[Cerebellum] steps={steps} K={k} "
            f"p50={stats.ms_p50:7.2f}ms p95={stats.ms_p95:7.2f}ms "
            f"peak={stats.peak_mem_mb:8.1f}MB",
            flush=True,
        )
        del cere
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def bench_pipeline(device, dtype, warmup, repeats) -> List[Stats]:
    """QFormer (default K=32) → cerebellum (default 4 steps), serial."""
    results: List[Stats] = []
    steps = 4
    k = 32
    for n_blocks in (1, 3, 5, 9):
        tok = build_world_tokenizer(
            WorldTokenizerConfig(world_dim=D, num_query_tokens=k, max_blocks=9)
        ).to(device=device, dtype=dtype)
        cere = build_fast_cerebellum(
            FastCerebellumConfig(
                action_model_type="DiT-B",
                action_dim=32,
                state_dim=64,
                action_horizon=24,
                num_inference_timesteps=steps,
            )
        ).to(device=device, dtype=dtype)
        tok.eval()
        cere.eval()
        blocks = _make_blocks(n_blocks, device, dtype)
        state = torch.randn(1, 1, 64, device=device, dtype=dtype)

        def run(tok=tok, cere=cere, blocks=blocks, state=state):
            with torch.inference_mode():
                world = tok(blocks, has_sink=True)
                _ = cere.predict_action(world, state)

        run()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        stats = _bench(
            f"pipeline blocks={n_blocks}",
            run,
            warmup=warmup,
            repeats=repeats,
            device=device,
            extra=f"K={k} steps={steps}",
        )
        results.append(stats)
        print(
            f"[Pipeline] blocks={n_blocks} K={k} steps={steps} "
            f"p50={stats.ms_p50:7.2f}ms p95={stats.ms_p95:7.2f}ms "
            f"peak={stats.peak_mem_mb:8.1f}MB",
            flush=True,
        )
        del tok, cere
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def _print_summary(all_stats: List[Stats]) -> None:
    print("\n================ summary ================")
    print(f"{'name':<32} {'p50_ms':>8} {'p95_ms':>8} {'mean_ms':>8} {'peak_MB':>10}  extra")
    for s in all_stats:
        print(
            f"{s.name:<32} {s.ms_p50:8.2f} {s.ms_p95:8.2f} {s.ms_mean:8.2f} "
            f"{s.peak_mem_mb:10.1f}  {s.extra}"
        )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument(
        "--only",
        default="all",
        choices=["all", "qformer", "cerebellum", "pipeline"],
        help="run a subset of benches",
    )
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; falling back to CPU (numbers not comparable).")
        device = torch.device("cpu")
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    if device.type == "cpu" and dtype == torch.bfloat16:
        # CPU bf16 path can be incomplete for some ops; keep fp32 on CPU.
        dtype = torch.float32

    print(
        f"Fast-Slow microbench device={device} dtype={dtype} "
        f"warmup={args.warmup} repeats={args.repeats}",
        flush=True,
    )
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)

    all_stats: List[Stats] = []
    if args.only in ("all", "qformer"):
        print("\n--- QFormer ---", flush=True)
        all_stats.extend(bench_qformer(device, dtype, args.warmup, args.repeats))
    if args.only in ("all", "cerebellum"):
        print("\n--- Cerebellum ---", flush=True)
        all_stats.extend(bench_cerebellum(device, dtype, args.warmup, args.repeats))
    if args.only in ("all", "pipeline"):
        print("\n--- QFormer → Cerebellum ---", flush=True)
        all_stats.extend(bench_pipeline(device, dtype, args.warmup, args.repeats))

    _print_summary(all_stats)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
