# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Fast-Slow WAM: extract real DreamZero ``vl_embs`` for the slow brain callback.
#
# Uses a non-invasive forward pre-hook on ``CausalWanModel.head`` (same capture
# point as ``vl_embs = x_video.clone()`` before the noise head). Keeps the last
# tensor whose sequence length matches a full image block (1760 for DROID-14B),
# filtering out the KV-init 880-token forwards (§11).

from __future__ import annotations

from typing import Any, Callable, Optional

import torch

# DreamZero-DROID 14B: 2 frames/block * frame_seqlen(880).
DEFAULT_TARGET_SEQ_LEN = 1760


def reset_brain_causal_state(policy: Any) -> None:
    """Clear DreamZero action-head state between independent trajectories."""
    action_head = policy.trained_model.action_head
    action_head.current_start_frame = 0
    for name in (
        "kv_cache1",
        "kv_cache_neg",
        "crossattn_cache",
        "crossattn_cache_neg",
        "clip_feas",
        "ys",
        "language",
    ):
        if hasattr(action_head, name):
            setattr(action_head, name, None)


def find_dit(policy: Any) -> torch.nn.Module:
    """Locate ``CausalWanModel`` inside a loaded ``GrootSimPolicy``."""
    action_head = policy.trained_model.action_head
    dit = getattr(action_head, "model", None)
    if dit is None or not hasattr(dit, "head"):
        raise RuntimeError(
            "Could not find action_head.model.head; module tree:\n"
            + "\n".join(n for n, _ in action_head.named_modules() if n.count(".") <= 1)
        )
    return dit


def make_brain_encode(
    policy: Any,
    *,
    target_seq_len: int = DEFAULT_TARGET_SEQ_LEN,
    video_only: bool = False,
) -> Callable[[Any], torch.Tensor]:
    """Build ``brain_encode(video_obs) -> vl_embs[1, target_seq_len, 5120]``.

    ``video_obs`` is a raw DROID observation dict (same keys as serve / verify).
    Each call runs one ``lazy_joint_forward_causal`` (continues the policy's
    causal KV session) and returns the last captured block with the target
    sequence length.

    Note: ``video_only=True`` currently trips a bug in
    ``GrootSimPolicy.lazy_joint_forward_causal`` (``batch.act`` missing after the
    video_only branch); default is ``False``. The hook still fires either way.
    """
    from tianshou.data import Batch

    dit = find_dit(policy)
    last: dict[str, Optional[torch.Tensor]] = {"t": None}

    def _pre_hook(_module, args_):
        x = args_[0] if args_ else None
        if isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[1] == target_seq_len:
            # Overwrite so we keep the final denoising step's representation.
            last["t"] = x.detach()

    handle = dit.head.register_forward_pre_hook(_pre_hook)

    def brain_encode(video_obs: Any) -> torch.Tensor:
        last["t"] = None
        with torch.inference_mode():
            policy.lazy_joint_forward_causal(Batch(obs=video_obs), video_only=video_only)
        if last["t"] is None:
            raise RuntimeError(
                f"brain_encode: no vl_embs with seq_len={target_seq_len} captured "
                "(KV-init 880-only forward? or hook target wrong)"
            )
        return last["t"]

    brain_encode.hook_handle = handle  # type: ignore[attr-defined]
    brain_encode.target_seq_len = target_seq_len  # type: ignore[attr-defined]
    return brain_encode


def normalize_state(policy: Any, obs: dict) -> torch.Tensor:
    """Run eval transforms and return cerebellum-ready ``state`` ``[B, 1, state_dim]``."""
    from tianshou.data import Batch

    batch = Batch(obs=obs)
    is_batched = policy._check_state_is_batched(batch.obs)
    if not is_batched:
        from groot.vla.model.n1_5.sim_policy import unsqueeze_dict_values

        batch.obs = unsqueeze_dict_values(batch.obs)
    batch = policy.apply(batch)
    state = batch.normalized_obs["state"]
    if not torch.is_tensor(state):
        state = torch.as_tensor(state)
    # Common layouts: [B, T, D] or [B, D]. Cerebellum wants [B, 1, D].
    if state.ndim == 2:
        state = state.unsqueeze(1)
    elif state.ndim == 3 and state.shape[1] != 1:
        state = state[:, -1:, :]
    device = next(policy.trained_model.parameters()).device
    # Match cerebellum dtype (bf16 under eval_bf16 serve path).
    dtype = torch.bfloat16 if getattr(policy, "eval_bf16", False) else torch.float32
    return state.to(device=device, dtype=dtype)
