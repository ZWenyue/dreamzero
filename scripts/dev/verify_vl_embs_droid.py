#!/usr/bin/env python3
"""Empirically verify the real DreamZero-DROID (14B) ``vl_embs`` interface.

Loads the real 14B checkpoint via ``GrootSimPolicy`` (same path the websocket
server uses), drives one causal inference on a dummy DROID observation, and
captures the true world-representation tensor.

How the capture works (non-invasive): in ``CausalWanModel._forward_blocks`` the
world representation is ``vl_embs = x_video.clone()`` taken *immediately before*
``self.head(x_video, ...)``. So a forward *pre*-hook on the DiT's ``head`` module
sees exactly that tensor as its first positional arg -- no need to thread any
``return_vl_embs`` flag through the sampling loop.

What we want to confirm against the Fast-Slow assumptions:
  - last-dim == 5120 (WAN 14B ``dim``), NOT the doc's old 3072;
  - per-forward sequence length (== 2 * frame_seqlen == 1760 for a fresh block,
    longer once the causal KV window has history);
  - dtype (expected bfloat16);
  - batch layout -- whether cond+uncond CFG doubles the batch at this point
    (so the cerebellum knows which half of ``vl_embs`` to consume);
  - that the P1 export point matches what the head actually receives.

Environment (RLinf .venv + DREAMZERO_PATH) and required deps:

    # in the RLinf .venv (torch 2.6 cu124), the dreamzero policy stack also needs:
    pip install diffusers "tianshou==0.5.1" albumentations decord

    export DREAMZERO_PATH=/path/to/dreamzero
    # conf.yaml uses heavy YAML anchors; lift OmegaConf's node-expansion cap:
    export OMEGACONF_MAX_YAML_EXPANDED_NODES=none
    python scripts/dev/verify_vl_embs_droid.py --model_path ./checkpoints/DreamZero-DROID

MEMORY / MACHINE REQUIREMENT: the 14B ``VLA.from_pretrained`` accumulates the full
~45GB state_dict in host RAM *and* instantiates the model in fp32 (~56GB) *and*
downloads the base Wan2.1-I2V-14B text/VAE components (their paths are null in the
checkpoint config) -- peak host RAM >110GB. A 46GB-RAM box OOM-kills (exit 137)
even with 64GB swap. Run on a machine with ample RAM, or first switch the load to
a bf16 / low-CPU-mem streaming path (the 48GB GPU itself is big enough to hold the
~40GB resident model). The GPU capture logic below is unaffected.

What to look for in the output: ``vl_embs shape=(B, 1760, 5120)`` (or a longer seq
once the causal KV window has history), dtype bfloat16, and whether B is doubled
(cond+uncond CFG) -- that tells the cerebellum which half to consume.
"""

from __future__ import annotations

import torch._dynamo
torch._dynamo.config.disable = True

import argparse
import os
import sys

import numpy as np
import torch
import torch.distributed as dist
from tianshou.data import Batch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy

# DROID observation keys the oxe_droid transform expects (mirrors serve_dreamzero_wan22.py).
VIDEO_KEYS = [
    "video.exterior_image_1_left",
    "video.exterior_image_2_left",
    "video.wrist_image_left",
]
STATE_JOINT_KEY = "state.joint_position"
STATE_GRIPPER_KEY = "state.gripper_position"
LANG_KEY = "annotation.language.action_text"


def _find_dit(policy):
    """Locate the CausalWanModel (DiT) inside the loaded policy."""
    action_head = policy.trained_model.action_head
    dit = getattr(action_head, "model", None)
    if dit is None or not hasattr(dit, "head"):
        raise RuntimeError(
            "Could not find action_head.model.head; module tree:\n"
            + "\n".join(n for n, _ in action_head.named_modules() if n.count(".") <= 1)
        )
    return dit


def _build_dummy_obs(h: int, w: int, prompt: str) -> dict:
    """One-frame dummy DROID observation (first-call semantics: single frame)."""
    obs = {}
    for k in VIDEO_KEYS:
        obs[k] = np.random.randint(0, 256, size=(1, h, w, 3), dtype=np.uint8)
    obs[STATE_JOINT_KEY] = np.zeros((1, 7), dtype=np.float64)
    obs[STATE_GRIPPER_KEY] = np.zeros((1, 1), dtype=np.float64)
    obs[LANG_KEY] = prompt
    return obs


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="./checkpoints/DreamZero-DROID")
    p.add_argument("--device", default="cuda:0")
    # DROID oxe transform expects (W, H) = (320, 180), not 176.
    p.add_argument("--height", type=int, default=180)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--prompt", default="pick up the object")
    args = p.parse_args()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group(backend="gloo", world_size=1, rank=0)

    print(f"Loading DreamZero-DROID (14B) from {args.model_path} ...", flush=True)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag.OXE_DROID,
        model_path=args.model_path,
        device=args.device,
    )
    print("Model loaded.", flush=True)

    dit = _find_dit(policy)
    print(f"DiT: {type(dit).__name__}; head: {type(dit.head).__name__}", flush=True)

    # Capture every tensor the head receives (== vl_embs, before the noise head).
    captures = []

    def _pre_hook(module, args_):
        x = args_[0] if args_ else None
        if isinstance(x, torch.Tensor):
            captures.append((tuple(x.shape), str(x.dtype), str(x.device)))

    handle = dit.head.register_forward_pre_hook(_pre_hook)

    obs = _build_dummy_obs(args.height, args.width, args.prompt)
    print("Running one causal inference on a dummy DROID observation ...", flush=True)
    with torch.inference_mode():
        result, video_pred = policy.lazy_joint_forward_causal(Batch(obs=obs))
    handle.remove()

    print("\n================ vl_embs capture ================")
    if not captures:
        print("!! head was never called -- the hook target is wrong or a cached path was taken.")
        return 1
    # Dedup consecutive identical shapes for readability.
    seen = []
    for c in captures:
        if not seen or seen[-1][0] != c:
            seen.append([c, 1])
        else:
            seen[-1][1] += 1
    for (shape, dtype, device), n in seen:
        print(f"  vl_embs shape={shape} dtype={dtype} device={device}  (x{n} calls)")

    last_dim = captures[0][0][-1]
    seq_len = captures[0][0][1] if len(captures[0][0]) >= 2 else None
    batch = captures[0][0][0]
    print("\n================ checks vs Fast-Slow assumptions ================")
    print(f"  last dim (cross_attention_dim): {last_dim}  -> {'OK 5120' if last_dim == 5120 else 'MISMATCH'}")
    print(f"  seq len (first forward):        {seq_len}   (expect 2*frame_seqlen=1760 for a fresh block)")
    print(f"  batch dim:                      {batch}   ({'CFG-doubled (cond+uncond)' if batch and batch % 2 == 0 and batch > 1 else 'single'})")
    print(f"  dtype:                          {captures[0][1]}")

    print("\n================ action output ================")
    try:
        keys = list(result.act.keys())
        print(f"  action keys: {keys}")
        for k in keys:
            v = result.act[k]
            print(f"    {k}: shape={tuple(v.shape) if hasattr(v, 'shape') else '?'}")
    except Exception as e:
        print(f"  (could not introspect result.act: {e})")
    if video_pred is not None and hasattr(video_pred, "shape"):
        print(f"  video_pred shape: {tuple(video_pred.shape)}")

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
