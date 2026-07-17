#!/usr/bin/env python3
"""P4 Fast-Slow serve-tick experiment (real 14B brain + QFormer + random cerebellum).

Wires ``FastSlowController`` to a real DreamZero-DROID brain via ``make_brain_encode``
(head pre-hook, last 1760-token ``vl_embs``), optional WorldTokenizer, and a
randomly-initialized FastCerebellum. Measures wall-clock per execution tick,
classified as:

  - brain_refresh: brain_encode + QFormer + cerebellum re-plan
  - cere_replan:   cerebellum re-plan on frozen world_tokens (no brain)
  - consume:       index into cached action chunk (no model forward)

This is the P4 wiring smoke + latency probe before patching the websocket serve.
Cerebellum weights are random — action values are meaningless; shapes/timing matter.

Run (RLinf .venv + Blackwell):

    export DREAMZERO_PATH=/path/to/dreamzero
    export PYTHONPATH="${DREAMZERO_PATH}:${PYTHONPATH}"
    export OMEGACONF_MAX_YAML_EXPANDED_NODES=none
    python scripts/dev/bench_fast_slow_serve_ticks.py \\
      --model_path ./checkpoints/DreamZero-DROID \\
      --device cuda:0 --N 2 --k 4 --ticks 16
"""

from __future__ import annotations

import torch._dynamo
torch._dynamo.config.disable = True

import argparse
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
import torch.distributed as dist

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastCerebellumConfig,
    RollingWindowConfig,
    VLEmbsRollingBuffer,
    WorldTokenizerConfig,
    build_fast_cerebellum,
    build_fast_slow_controller,
    build_world_tokenizer,
    make_brain_encode,
    normalize_state,
)
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

VIDEO_KEYS = [
    "video.exterior_image_1_left",
    "video.exterior_image_2_left",
    "video.wrist_image_left",
]
STATE_JOINT_KEY = "state.joint_position"
STATE_GRIPPER_KEY = "state.gripper_position"
LANG_KEY = "annotation.language.action_text"


def _build_dummy_obs(h: int, w: int, prompt: str, joint: np.ndarray | None = None) -> dict:
    obs = {}
    for k in VIDEO_KEYS:
        obs[k] = np.random.randint(0, 256, size=(1, h, w, 3), dtype=np.uint8)
    if joint is None:
        joint = np.zeros((1, 7), dtype=np.float64)
    obs[STATE_JOINT_KEY] = joint.astype(np.float64)
    obs[STATE_GRIPPER_KEY] = np.zeros((1, 1), dtype=np.float64)
    obs[LANG_KEY] = prompt
    return obs


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _summarize(name: str, times_ms: List[float]) -> None:
    if not times_ms:
        print(f"  {name}: (no samples)")
        return
    s = sorted(times_ms)
    print(
        f"  {name}: n={len(s)}  p50={_percentile(s, 50):.1f}ms  "
        f"p95={_percentile(s, 95):.1f}ms  mean={sum(s)/len(s):.1f}ms  "
        f"min={s[0]:.1f}ms  max={s[-1]:.1f}ms"
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./checkpoints/DreamZero-DROID")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--height", type=int, default=180)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--prompt", default="pick up the object")
    p.add_argument("--N", type=int, default=2, help="brain_refresh_interval")
    p.add_argument("--k", type=int, default=4, help="replan_interval")
    p.add_argument("--chunk", type=int, default=24, help="action_chunk_size")
    p.add_argument("--ticks", type=int, default=16, help="execution ticks to run")
    p.add_argument("--warmup-brain", type=int, default=1, help="discard first N brain refreshes")
    p.add_argument("--no-qformer", action="store_true")
    p.add_argument("--cere-steps", type=int, default=4)
    p.add_argument("--max-blocks", type=int, default=9)
    args = p.parse_args()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29502")
        dist.init_process_group(backend="gloo", world_size=1, rank=0)

    device = torch.device(args.device)
    print(f"Loading DreamZero-DROID (14B) from {args.model_path} ...", flush=True)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag.OXE_DROID,
        model_path=args.model_path,
        device=args.device,
    )
    print("Model loaded.", flush=True)

    brain = make_brain_encode(policy, video_only=False)
    buf = VLEmbsRollingBuffer(
        RollingWindowConfig(max_blocks=args.max_blocks, keep_first_block=True)
    )
    tok = None
    if not args.no_qformer:
        tok = build_world_tokenizer(
            WorldTokenizerConfig(world_dim=5120, num_query_tokens=32, max_blocks=args.max_blocks)
        ).to(device=device, dtype=torch.bfloat16)
        tok.eval()

    cere = build_fast_cerebellum(
        FastCerebellumConfig(
            action_model_type="DiT-B",
            action_dim=32,
            state_dim=64,
            action_horizon=args.chunk,
            num_inference_timesteps=args.cere_steps,
        )
    ).to(device=device, dtype=torch.bfloat16)
    cere.eval()

    ctrl = build_fast_slow_controller(
        brain_encode=brain,
        cerebellum=cere,
        brain_refresh_interval=args.N,
        replan_interval=args.k,
        action_chunk_size=args.chunk,
        world_buffer=buf,
        world_tokenizer=tok,
    )

    print(
        f"Controller N={args.N} k={args.k} chunk={args.chunk} "
        f"qformer={not args.no_qformer} cere_steps={args.cere_steps} ticks={args.ticks}",
        flush=True,
    )

    times: Dict[str, List[float]] = defaultdict(list)
    joint = np.zeros((1, 7), dtype=np.float64)

    for t in range(args.ticks):
        # Mild state drift so normalize_state isn't a pure constant (still dummy).
        joint = joint + 0.001 * np.random.randn(1, 7)
        obs = _build_dummy_obs(args.height, args.width, args.prompt, joint=joint)
        state = normalize_state(policy, obs)

        brain_before = ctrl.brain_calls
        cere_before = ctrl.cerebellum_calls

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        action = ctrl.select_action(video_obs=obs, state=state)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        assert tuple(action.shape) == (1, 32), action.shape
        assert torch.isfinite(action.float()).all()

        did_brain = ctrl.brain_calls > brain_before
        did_cere = ctrl.cerebellum_calls > cere_before
        if did_brain:
            kind = "brain_refresh"
        elif did_cere:
            kind = "cere_replan"
        else:
            kind = "consume"

        # Skip first brain refreshes (compile / KV warm).
        skip = did_brain and ctrl.brain_calls <= args.warmup_brain
        tag = " (warmup, skipped from stats)" if skip else ""
        print(
            f"  tick={t:02d} kind={kind:<14} {dt_ms:8.1f}ms  "
            f"action[0,:4]={action[0, :4].float().cpu().numpy()}  "
            f"brain={ctrl.brain_calls} cere={ctrl.cerebellum_calls} "
            f"buf_blocks={buf.num_blocks}{tag}",
            flush=True,
        )
        if not skip:
            times[kind].append(dt_ms)
            times["all"].append(dt_ms)

    print("\n================ Fast-Slow serve-tick latency ================")
    print(f"  counters: brain={ctrl.brain_calls} cere={ctrl.cerebellum_calls} tick={ctrl.tick}")
    print(f"  buffer blocks={buf.num_blocks} tokens≈{buf.num_tokens}")
    if ctrl.vl_embs is not None:
        print(f"  frozen world_tokens shape={tuple(ctrl.vl_embs.shape)} dtype={ctrl.vl_embs.dtype}")
    for kind in ("brain_refresh", "cere_replan", "consume", "all"):
        _summarize(kind, times[kind])

    # Sanity vs microbench expectations.
    if times["cere_replan"]:
        p50 = _percentile(sorted(times["cere_replan"]), 50)
        print(f"\n  note: cere_replan p50={p50:.1f}ms (component microbench ~13ms @ steps=4; "
              f"serve path includes normalize_state / host sync)")
    if times["brain_refresh"]:
        p50 = _percentile(sorted(times["brain_refresh"]), 50)
        print(f"  note: brain_refresh p50={p50:.1f}ms (14B warm ~4450ms + QFormer + cere)")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
