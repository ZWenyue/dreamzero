# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified for DreamZero Fast-Slow WAM (fast cerebellum).
#
# Ported and adapted from DiT4DiT
# (model/modules/action_model/ActionDiT.py :: FlowmatchingActionHead).
#
# Key differences from the DiT4DiT original:
#   - No dependency on OmegaConf / `full_config.framework.action_model`.
#     Configuration is an explicit dataclass (`FastCerebellumConfig`).
#   - `cross_attention_dim` is expected to match the DreamZero WAN DiT hidden
#     dim (3072) so the cerebellum can cross-attend to the frozen `vl_embs`
#     produced by `_forward_blocks(..., return_vl_embs=True)`.
#   - `action_dim` / `state_dim` / `action_horizon` default to DROID values
#     (8 / 8 / 24), aligned with `num_action_per_block=24`.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.distributions import Beta

from .action_encoder import ActionEncoder
from .cross_attention_dit import DiT


# Size presets: inner_dim == input_embedding_dim == num_attention_heads * attention_head_dim.
DiTConfig = {
    "DiT-B": {"input_embedding_dim": 768, "attention_head_dim": 64, "num_attention_heads": 12},
    "DiT-L": {"input_embedding_dim": 1536, "attention_head_dim": 48, "num_attention_heads": 32},
}


def _default_diffusion_model_cfg() -> dict:
    # Mirrors DiT4DiT's shipped `diffusion_model_cfg`, with cross_attention_dim
    # pointed at the DreamZero WAN DiT hidden dim. The released DreamZero-DROID
    # checkpoint is 14B (Wan2.1-I2V-14B backbone) with dim=5120, so the cerebellum
    # cross-attends to 5120-dim vl_embs / world_tokens.
    return {
        "cross_attention_dim": 5120,
        "dropout": 0.2,
        "final_dropout": True,
        "interleave_self_attention": True,
        "norm_type": "ada_norm",
        "num_layers": 16,
        "output_dim": 2560,
        "positional_embeddings": None,
    }


@dataclass
class FastCerebellumConfig:
    """Explicit config for the Fast-Slow WAM fast cerebellum.

    Replaces DiT4DiT's OmegaConf `framework.action_model` node.
    """

    action_model_type: str = "DiT-B"  # "DiT-B" | "DiT-L"
    hidden_size: int = 2560  # hidden width of state_encoder / action_decoder MLPs

    # DreamZero-DROID pads actions to max_action_dim=32 and state to max_state_dim=64
    # (real DROID action is 7 joint + 1 gripper = 8, masked within the 32 slots).
    # The cerebellum imitates the padded teacher and relies on action_mask.
    action_dim: int = 32     # max_action_dim (real DROID 8, padded/masked to 32)
    state_dim: int = 64      # max_state_dim; set to 0/None to disable state token
    action_horizon: int = 24  # aligned with num_action_per_block

    num_inference_timesteps: int = 4
    num_timestep_buckets: int = 1000
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999

    add_pos_embed: bool = True
    max_seq_len: int = 1024

    diffusion_model_cfg: dict = field(default_factory=_default_diffusion_model_cfg)


class FastCerebellum(nn.Module):
    """Cross-attention flow-matching action DiT (the "fast cerebellum").

    Consumes a frozen world representation ``vl_embs`` (from the slow WAN DiT)
    plus the current robot ``state`` and produces an action chunk via a few
    Euler flow-matching steps.
    """

    def __init__(self, config: FastCerebellumConfig):
        super().__init__()
        self.config = config

        action_model_cfg = dict(DiTConfig[config.action_model_type])
        self.input_embedding_dim = action_model_cfg["input_embedding_dim"]

        # Merge size preset with the (optionally overridden) diffusion model cfg.
        diffusion_model_cfg = {**action_model_cfg, **dict(config.diffusion_model_cfg)}
        self.model = DiT(**diffusion_model_cfg)

        self.action_dim = config.action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps
        self.num_timestep_buckets = config.num_timestep_buckets

        self.state_encoder = (
            nn.Sequential(
                nn.Linear(config.state_dim, config.hidden_size),
                nn.ReLU(),
                nn.Linear(config.hidden_size, self.input_embedding_dim),
            )
            if config.state_dim
            else None
        )

        self.action_encoder = ActionEncoder(
            action_dim=config.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        self.action_decoder = nn.Sequential(
            nn.Linear(self.model.config.output_dim, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.action_dim),
        )

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(config.noise_beta_alpha, config.noise_beta_beta)

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        return sample / self.config.noise_s

    def _encode_state(self, state: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if state is None or self.state_encoder is None:
            return None
        return self.state_encoder(state)

    def forward(
        self,
        vl_embs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        encoder_attention_mask=None,
    ) -> torch.Tensor:
        """Rectified-flow training loss (velocity MSE). Not used in M2 (no
        training), kept for the P3 distillation / joint-finetune stage.

        vl_embs:      (B, S, cross_attention_dim)
        actions:      (B, T_action, action_dim)
        action_mask:  (B, T_action, action_dim)
        state:        (B, 1, state_dim) or None
        """
        device = vl_embs.device

        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]

        noisy_trajectory = (1 - t) * actions + t * noise
        velocity = noise - actions

        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)

        state_features = self._encode_state(state)

        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        sa_embs = (
            torch.cat((state_features, action_features), dim=1)
            if state_features is not None
            else action_features
        )

        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,
        )

        pred = self.action_decoder(model_output)
        pred_actions = pred[:, -actions.shape[1]:]

        loss = ((pred_actions - velocity) ** 2) * action_mask
        loss = loss.sum() / action_mask.sum()
        return loss

    @torch.no_grad()
    def predict_action(
        self,
        vl_embs: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Euler flow-matching sampling (noise at t=1 -> clean at t=0).

        vl_embs: (B, S, cross_attention_dim)  -- frozen world representation
        state:   (B, 1, state_dim) or None    -- current proprioception
        returns: (B, action_horizon, action_dim)
        """
        batch_size = vl_embs.shape[0]
        device = vl_embs.device

        actions = torch.randn(
            size=(batch_size, self.action_horizon, self.action_dim),
            dtype=vl_embs.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps

        state_features = self._encode_state(state)

        for t in range(num_steps):
            t_cont = 1.0 - t / float(num_steps)
            t_discretized = int(t_cont * self.num_timestep_buckets)

            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(actions, timesteps_tensor)
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            sa_embs = (
                torch.cat((state_features, action_features), dim=1)
                if state_features is not None
                else action_features
            )

            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embs,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)
            pred_velocity = pred[:, -self.action_horizon:]

            actions = actions - dt * pred_velocity
        return actions

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


def build_fast_cerebellum(config: Optional[FastCerebellumConfig] = None, **overrides) -> FastCerebellum:
    """Factory: build a FastCerebellum from a config (or defaults + overrides)."""
    if config is None:
        config = FastCerebellumConfig(**overrides)
    elif overrides:
        # Shallow override of dataclass fields.
        from dataclasses import replace

        config = replace(config, **overrides)
    return FastCerebellum(config)
