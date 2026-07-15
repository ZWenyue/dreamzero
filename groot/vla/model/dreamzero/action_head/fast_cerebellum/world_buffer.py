"""Rolling-window buffer for the Fast-Slow WAM world representation (§4.2).

Motivation
----------
In DreamZero the action tokens do *not* attend only to the current image block:
each action block attends the current block plus all historical video blocks'
KV, truncated to the causal window (``max_attention_size``). So the ``vl_embs``
that the fast cerebellum consumes must be a *rolling window of recent video
blocks*, not a single 100-token block -- otherwise the cerebellum loses temporal
context (dynamics, contact history).

This buffer accumulates per-brain-refresh ``vl_embs`` blocks and exposes a
rolling concatenation aligned to the causal window. It is deliberately model-
and scheduler-agnostic so it can be unit-tested on CPU.

Window policy
-------------
- ``max_blocks``: keep at most this many most-recent blocks (primary knob;
  mirrors the block-wise causal window).
- ``keep_first_block``: additionally always retain the very first block as an
  attention *sink*, mirroring DreamZero's ``action_to_first`` mask edge.
- ``max_tokens``: optional hard cap on total window length in tokens (align to
  ``max_attention_size``); trims the oldest non-sink tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class RollingWindowConfig:
    max_blocks: int = 9                 # number of recent brain-refresh blocks to retain
    keep_first_block: bool = False      # keep the very first block as an attention sink
    max_tokens: Optional[int] = None    # optional hard cap on total window tokens

    def __post_init__(self) -> None:
        if self.max_blocks < 1:
            raise ValueError("max_blocks must be >= 1")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1 when set")


class VLEmbsRollingBuffer:
    """Accumulates ``vl_embs`` blocks and returns a rolling causal window.

    Each appended block is expected to have shape ``[B, L_block, D]`` (e.g.
    ``[B, 100, 3072]`` for one DreamZero image block). ``get()`` returns the
    concatenation of the retained blocks in temporal order, shape
    ``[B, L_window, D]``.
    """

    def __init__(self, config: Optional[RollingWindowConfig] = None) -> None:
        self.config = config or RollingWindowConfig()
        self.reset()

    def reset(self) -> None:
        self._blocks: List[torch.Tensor] = []
        self._first_block: Optional[torch.Tensor] = None

    @property
    def is_empty(self) -> bool:
        return len(self._blocks) == 0 and self._first_block is None

    def append(self, block: torch.Tensor) -> None:
        if block.dim() != 3:
            raise ValueError(
                f"vl_embs block must be [B, L, D] (3 dims), got shape {tuple(block.shape)}"
            )
        if self.config.keep_first_block and self._first_block is None:
            self._first_block = block
        self._blocks.append(block)
        # Truncate the recent-block queue to at most max_blocks
        # (reserve one slot for the sink when keep_first_block is on).
        recent_cap = self.config.max_blocks
        if self.config.keep_first_block:
            recent_cap = max(1, self.config.max_blocks - 1)
        if len(self._blocks) > recent_cap:
            self._blocks = self._blocks[-recent_cap:]

    def _retained_blocks(self) -> List[torch.Tensor]:
        blocks = list(self._blocks)
        if self.config.keep_first_block and self._first_block is not None:
            # Prepend the sink unless it is already the head of the recent queue.
            if not blocks or blocks[0] is not self._first_block:
                blocks = [self._first_block] + blocks
        return blocks

    @property
    def num_blocks(self) -> int:
        return len(self._retained_blocks())

    @property
    def num_tokens(self) -> int:
        return sum(b.shape[1] for b in self._retained_blocks())

    def get_blocks(self) -> List[torch.Tensor]:
        """Return retained blocks in temporal order (oldest first), boundaries intact.

        When ``keep_first_block`` is set, the first element is the attention sink.
        This is the input the ``WorldTokenizer`` (QFormer) consumes so it can add a
        per-block temporal index before compressing; ``get()`` (the flat concat) is
        kept for the no-QFormer degenerate path.
        """
        return self._retained_blocks()

    def get(self) -> Optional[torch.Tensor]:
        """Return the current rolling window ``[B, L_window, D]`` or None if empty."""
        blocks = self._retained_blocks()
        if not blocks:
            return None
        window = torch.cat(blocks, dim=1)

        max_tokens = self.config.max_tokens
        if max_tokens is not None and window.shape[1] > max_tokens:
            if self.config.keep_first_block and self._first_block is not None:
                sink = blocks[0]
                sink_len = sink.shape[1]
                rest = window[:, sink_len:]
                keep_rest = max_tokens - sink_len
                if keep_rest <= 0:
                    # Window cap smaller than the sink block: keep the newest tokens of the sink.
                    window = sink[:, -max_tokens:]
                else:
                    window = torch.cat([sink, rest[:, -keep_rest:]], dim=1)
            else:
                window = window[:, -max_tokens:]
        return window
