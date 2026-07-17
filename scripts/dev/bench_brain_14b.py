#!/usr/bin/env python3
"""Warm 14B DreamZero-DROID inference microbench (§7.3 P0 baseline).

Loads the real checkpoint once, warms up, then times repeated
``lazy_joint_forward_causal`` calls (wall-clock + CUDA sync).

Run (RLinf .venv + Blackwell):

    export DREAMZERO_PATH=/path/to/dreamzero
    export PYTHONPATH="${DREAMZERO_PATH}:${PYTHONPATH}"
    export OMEGACONF_MAX_YAML_EXPANDED_NODES=none
    python scripts/dev/bench_brain_14b.py \
      --model_path ./checkpoints/DreamZero-DROID --device cuda:0
"""

from __future__ import annotations

import torch._dynamo
torch._dynamo.config.disable = True

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from tianshou.data import Batch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

VIDEO_KEYS = [
    "video.exterior_image_1_left",
    "video.exterior_image_2_left",
    "video.wrist_image_left",
]
STATE_JOINT_KEY = "state.joint_position"
STATE_GRIPPER_KEY = "state.gripper_position"
LANG_KEY = "annotation.language.action_text"


def _build_dummy_obs(h: int, w: int, prompt: str) -> dict:
    obs = {}
    for k in VIDEO_KEYS:
        obs[k] = np.random.randint(0, 256, size=(1, h, w, 3), dtype=np.uint8)
    obs[STATE_JOINT_KEY] = np.zeros((1, 7), dtype=np.float64)
    obs[STATE_GRIPPER_KEY] = np.zeros((1, 1), dtype=np.float64)
    obs[LANG_KEY] = prompt
    return obs


def _percentile(sorted_vals, p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./checkpoints/DreamZero-DROID")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--height", type=int, default=180)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--prompt", default="pick up the object")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29501")
        dist.init_process_group(backend="gloo", world_size=1, rank=0)

    device = torch.device(args.device)
    print(f"Loading DreamZero-DROID (14B) from {args.model_path} ...", flush=True)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag.OXE_DROID,
        model_path=args.model_path,
        device=args.device,
    )
    print("Model loaded.", flush=True)

    obs = _build_dummy_obs(args.height, args.width, args.prompt)

    print(f"Warmup ×{args.warmup} ...", flush=True)
    for i in range(args.warmup):
        with torch.inference_mode():
            policy.lazy_joint_forward_causal(Batch(obs=obs))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        print(f"  warmup {i + 1}/{args.warmup} done", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    times_ms = []
    print(f"Timed repeats ×{args.repeats} ...", flush=True)
    for i in range(args.repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            policy.lazy_joint_forward_causal(Batch(obs=obs))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        print(f"  repeat {i + 1}/{args.repeats}: {dt_ms:.1f} ms", flush=True)

    times_ms.sort()
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )
    print("\n================ 14B warm inference ================")
    print(f"  p50:  {_percentile(times_ms, 50):.1f} ms")
    print(f"  p95:  {_percentile(times_ms, 95):.1f} ms")
    print(f"  mean: {sum(times_ms) / len(times_ms):.1f} ms")
    print(f"  min:  {times_ms[0]:.1f} ms")
    print(f"  max:  {times_ms[-1]:.1f} ms")
    print(f"  peak CUDA alloc: {peak_mb:.1f} MB")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
