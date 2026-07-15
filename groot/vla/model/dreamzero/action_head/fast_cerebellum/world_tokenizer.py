# Copyright 2025 NVIDIA Corp. and affiliates. All rights reserved.
# Modified for DreamZero Fast-Slow WAM (QFormer / world-token compression).
#
# Perceiver-Resampler-style QFormer that compresses the rolling window of
# ``vl_embs`` blocks into a fixed number of ``world_tokens`` (§4.2 / ADR-0001).
#
# Design decisions (see docs/adr/0001-qformer-world-token-interface.md):
#   - Runs once per brain refresh; its output is the frozen latent the cerebellum
#     cross-attends to every execution tick.
#   - K learnable query tokens; per layer [cross-attn(query <- window) ->
#     query self-attn -> FFN]. Queries live in ``inner_dim`` (768, = DiT-B), the
#     final projection lifts them to ``world_dim`` (3072, = WAN DiT hidden dim),
#     so the cerebellum's ``cross_attention_dim=3072`` is unchanged.
#   - A learnable block-index embedding is added to each window token *before*
#     compression, injecting cross-block temporal order (the reason §4.2 keeps a
#     rolling window at all). Blocks are indexed by recency (newest = 0); the
#     optional attention-sink block gets a dedicated index.

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
from diffusers.models.attention import Attention, FeedForward


@dataclass
class WorldTokenizerConfig:
    """Config for the QFormer that produces ``world_tokens``."""

    world_dim: int = 5120          # in/out feature dim (= WAN DiT hidden dim, = vl_embs last dim; DROID-14B)
    num_query_tokens: int = 32     # K (ablation: {16, 32, 64})
    num_layers: int = 2            # Perceiver-Resampler depth
    num_attention_heads: int = 12  # inner_dim = heads * head_dim = 768 (DiT-B width)
    attention_head_dim: int = 64
    ffn_mult: int = 4
    dropout: float = 0.0
    max_blocks: int = 9            # size of the block-index embedding table (recency slots)
    add_block_index: bool = True   # inject cross-block temporal order (ablation knob)

    def __post_init__(self) -> None:
        if self.num_query_tokens < 1:
            raise ValueError("num_query_tokens (K) must be >= 1")
        if self.num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if self.max_blocks < 1:
            raise ValueError("max_blocks must be >= 1")

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim


class _ResamplerLayer(nn.Module):
    """One [cross-attn -> query self-attn -> FFN] block, pre-norm + residual."""

    def __init__(self, cfg: WorldTokenizerConfig):
        super().__init__()
        d = cfg.inner_dim

        # cross-attn: queries (inner_dim) attend the window (world_dim) K/V.
        self.norm_cross_q = nn.LayerNorm(d)
        self.norm_cross_kv = nn.LayerNorm(cfg.world_dim)
        self.cross_attn = Attention(
            query_dim=d,
            cross_attention_dim=cfg.world_dim,
            heads=cfg.num_attention_heads,
            dim_head=cfg.attention_head_dim,
            dropout=cfg.dropout,
            bias=False,
            out_bias=True,
        )

        # self-attn: queries attend each other so the K tokens co-organize.
        self.norm_self = nn.LayerNorm(d)
        self.self_attn = Attention(
            query_dim=d,
            heads=cfg.num_attention_heads,
            dim_head=cfg.attention_head_dim,
            dropout=cfg.dropout,
            bias=False,
            out_bias=True,
        )

        self.norm_ff = nn.LayerNorm(d)
        self.ff = FeedForward(
            d,
            dropout=cfg.dropout,
            activation_fn="geglu",
            inner_dim=d * cfg.ffn_mult,
        )

    def forward(self, queries: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
        queries = queries + self.cross_attn(
            self.norm_cross_q(queries),
            encoder_hidden_states=self.norm_cross_kv(window),
        )
        queries = queries + self.self_attn(self.norm_self(queries))
        queries = queries + self.ff(self.norm_ff(queries))
        return queries


class WorldTokenizer(nn.Module):
    """Compress a rolling window of ``vl_embs`` blocks into fixed ``world_tokens``.

    forward(blocks, has_sink) -> [B, K, world_dim]
        ``blocks``: list of ``[B, L_i, world_dim]`` tensors in *temporal* order
                    (oldest first; when ``has_sink`` the first element is the
                    attention-sink block).
        returns:    ``[B, K, world_dim]`` -- the frozen latent for the cerebellum.
    """

    def __init__(self, config: Optional[WorldTokenizerConfig] = None):
        super().__init__()
        self.config = config or WorldTokenizerConfig()
        cfg = self.config
        d = cfg.inner_dim

        self.query_tokens = nn.Parameter(torch.randn(cfg.num_query_tokens, d) * 0.02)

        if cfg.add_block_index:
            # rows [0 .. max_blocks-1] = recency (0 = newest); row [max_blocks] = sink tag.
            self.block_index_embedding = nn.Embedding(cfg.max_blocks + 1, cfg.world_dim)
            nn.init.normal_(self.block_index_embedding.weight, mean=0.0, std=0.02)
        else:
            self.block_index_embedding = None

        self.layers = nn.ModuleList([_ResamplerLayer(cfg) for _ in range(cfg.num_layers)])

        self.norm_out = nn.LayerNorm(d)
        self.proj_out = nn.Linear(d, cfg.world_dim)

        print(
            "Total number of WorldTokenizer (QFormer) parameters: ",
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )

    def _sink_index(self) -> int:
        return self.config.max_blocks

    def _add_block_index(self, blocks: List[torch.Tensor], has_sink: bool) -> List[torch.Tensor]:
        if self.block_index_embedding is None:
            return blocks
        device = blocks[0].device
        n = len(blocks)
        out: List[torch.Tensor] = []
        # Non-sink blocks are indexed by recency (newest = 0), capped at max_blocks-1.
        # ``has_sink`` marks blocks[0] as the sink -> dedicated index.
        recency_cap = self.config.max_blocks - 1
        for i, blk in enumerate(blocks):
            if has_sink and i == 0:
                idx = self._sink_index()
            else:
                # position from the newest end; the newest block gets recency 0.
                recency = (n - 1) - i
                idx = min(recency, recency_cap)
            idx_t = torch.tensor(idx, dtype=torch.long, device=device)
            out.append(blk + self.block_index_embedding(idx_t)[None, None, :])
        return out

    def forward(self, blocks: List[torch.Tensor], has_sink: bool = False) -> torch.Tensor:
        if not blocks:
            raise ValueError("WorldTokenizer.forward requires a non-empty list of blocks")

        blocks = self._add_block_index(blocks, has_sink)
        window = torch.cat(blocks, dim=1)  # [B, L_window, world_dim]

        batch_size = window.shape[0]
        queries = self.query_tokens[None].expand(batch_size, -1, -1).to(window.dtype)

        for layer in self.layers:
            queries = layer(queries, window)

        world_tokens = self.proj_out(self.norm_out(queries))  # [B, K, world_dim]
        return world_tokens

    @property
    def num_query_tokens(self) -> int:
        return self.config.num_query_tokens

    @property
    def device(self):
        return self.query_tokens.device

    @property
    def dtype(self):
        return self.query_tokens.dtype


def build_world_tokenizer(config: Optional[WorldTokenizerConfig] = None, **overrides) -> WorldTokenizer:
    """Factory: build a WorldTokenizer from a config (or defaults + overrides)."""
    if config is None:
        config = WorldTokenizerConfig(**overrides)
    elif overrides:
        from dataclasses import replace

        config = replace(config, **overrides)
    return WorldTokenizer(config)
