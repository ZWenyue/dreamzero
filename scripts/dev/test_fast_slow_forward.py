"""Fast-Slow WAM (M2) forward smoke test.

Verifies that the fast cerebellum can consume a frozen world representation
``vl_embs`` (shape [B, S, 5120], matching the WAN DiT hidden dim) plus the
current robot ``state`` and produce a well-shaped action chunk.

This is a shape/dtype/wiring check only. The cerebellum is randomly
initialized here (no training), so the numeric output is meaningless -- M2 only
requires that the forward pass runs and dimensions line up.

Run (in the DreamZero training env, which must have `torch` and `diffusers`):

    python scripts/dev/test_fast_slow_forward.py
    python scripts/dev/test_fast_slow_forward.py --model DiT-L --steps 8 --device cuda

Optional end-to-end check (requires model weights + full config) -- see
`--with-dit`, disabled by default.
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys

# Allow running as a plain script (python scripts/dev/test_fast_slow_forward.py)
# without installing the repo: put the dreamzero repo root (the dir containing
# `groot/`) on sys.path.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastCerebellumConfig,
    build_fast_cerebellum,
)


# DreamZero-DROID 14B geometry (Wan2.1-I2V-14B backbone dim=5120)
WAN_DIT_DIM = 5120            # DiT hidden dim -> vl_embs / world_tokens last dim
VIDEO_TOKENS_PER_BLOCK = 100  # smoke length; real image block is ~1760 (2 * 880)
ACTION_HORIZON = 24           # num_action_per_block
ACTION_DIM = 32               # max_action_dim (real DROID 8, padded/masked to 32)
STATE_DIM = 64                # max_state_dim


def test_cerebellum_forward(args) -> None:
    device = torch.device(args.device)
    dtype = torch.float32

    config = FastCerebellumConfig(
        action_model_type=args.model,
        action_dim=ACTION_DIM,
        state_dim=STATE_DIM,
        action_horizon=ACTION_HORIZON,
        num_inference_timesteps=args.steps,
    )
    # Hard constraint: cross-attn K/V projection dim must equal vl_embs dim.
    assert config.diffusion_model_cfg["cross_attention_dim"] == WAN_DIT_DIM, (
        f"cross_attention_dim must match the WAN DiT hidden dim ({WAN_DIT_DIM})"
    )

    cerebellum = build_fast_cerebellum(config).to(device=device, dtype=dtype)
    cerebellum.eval()

    batch_size = args.batch_size
    vl_embs = torch.randn(batch_size, VIDEO_TOKENS_PER_BLOCK, WAN_DIT_DIM, device=device, dtype=dtype)
    state = torch.randn(batch_size, 1, STATE_DIM, device=device, dtype=dtype)

    action_chunk = cerebellum.predict_action(vl_embs, state)

    expected = (batch_size, ACTION_HORIZON, ACTION_DIM)
    assert tuple(action_chunk.shape) == expected, (
        f"unexpected action shape {tuple(action_chunk.shape)}, expected {expected}"
    )
    assert torch.isfinite(action_chunk).all(), "action chunk contains NaN/Inf"

    # Also exercise the state-less path (state_dim disabled).
    config_no_state = FastCerebellumConfig(
        action_model_type=args.model,
        action_dim=ACTION_DIM,
        state_dim=0,
        action_horizon=ACTION_HORIZON,
        num_inference_timesteps=args.steps,
    )
    cerebellum_ns = build_fast_cerebellum(config_no_state).to(device=device, dtype=dtype).eval()
    action_chunk_ns = cerebellum_ns.predict_action(vl_embs, state=None)
    assert tuple(action_chunk_ns.shape) == expected
    assert torch.isfinite(action_chunk_ns).all()

    print(
        f"[OK] cerebellum forward: vl_embs {tuple(vl_embs.shape)} + state "
        f"{tuple(state.shape)} -> action {tuple(action_chunk.shape)} "
        f"(model={args.model}, steps={args.steps}, device={device})"
    )


def test_dit_vl_embs_api() -> None:
    """Confirm the WAN DiT exposes the `return_vl_embs` tap (P1) without loading weights."""
    from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import (
        CausalWanModel,
    )

    sig = inspect.signature(CausalWanModel._forward_inference)
    assert "return_vl_embs" in sig.parameters, (
        "_forward_inference is missing the `return_vl_embs` parameter (P1)"
    )
    print("[OK] WAN DiT `_forward_inference(return_vl_embs=...)` API is present")


def test_end_to_end_with_dit(args) -> None:
    """Optional: tap real vl_embs from a loaded WAN DiT and feed the cerebellum.

    Requires model weights and the full runtime config, so it is opt-in via
    `--with-dit`. Left as a documented stub: wire up your usual DreamZero model
    construction, then call
        _, _, _, vl_embs = model._forward_inference(..., return_vl_embs=True)
        cerebellum.predict_action(vl_embs, state)
    and assert vl_embs.shape[-1] == 5120.
    """
    raise SystemExit(
        "--with-dit end-to-end check is a stub: instantiate the WAN DiT with "
        "weights in your training env, call _forward_inference(..., "
        "return_vl_embs=True), and feed the returned vl_embs to "
        "cerebellum.predict_action(). See docstring."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast-Slow WAM M2 forward smoke test")
    parser.add_argument("--model", default="DiT-B", choices=["DiT-B", "DiT-L"])
    parser.add_argument("--steps", type=int, default=4, help="flow-matching inference steps")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--with-dit", action="store_true", help="run optional end-to-end DiT tap")
    args = parser.parse_args()

    test_dit_vl_embs_api()
    test_cerebellum_forward(args)
    if args.with_dit:
        test_end_to_end_with_dit(args)

    print("All Fast-Slow WAM M2 forward checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
