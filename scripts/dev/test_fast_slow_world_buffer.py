"""Fast-Slow WAM rolling-window vl_embs buffer (§4.2) CPU unit test.

Verifies the rolling causal-window buffer and its integration with the
async scheduler, without GPU or training:
  - window grows block-by-block then saturates at max_blocks;
  - block-wise truncation keeps the most-recent blocks;
  - keep_first_block retains the very first block as an attention sink;
  - max_tokens caps the total window length (trimming oldest non-sink tokens);
  - inside the controller the window rolls on brain refresh and stays frozen
    between refreshes (latent residency).

Run (torch required; CPU is fine):

    python scripts/dev/test_fast_slow_world_buffer.py
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastSlowController,
    FastSlowScheduleConfig,
    RollingWindowConfig,
    VLEmbsRollingBuffer,
)

L = 100  # tokens per block (one DreamZero image block)
D = 4    # tiny hidden dim for the test


def _block(tag: int) -> torch.Tensor:
    return torch.full((1, L, D), float(tag))


def _block_tags(window: torch.Tensor) -> list[float]:
    """Tag at the start of each L-token block within the window."""
    n = window.shape[1] // L
    return [window[0, i * L, 0].item() for i in range(n)]


def test_growth_and_saturation():
    buf = VLEmbsRollingBuffer(RollingWindowConfig(max_blocks=3))
    assert buf.is_empty and buf.get() is None
    lengths = []
    for tag in range(5):
        buf.append(_block(tag))
        lengths.append(buf.get().shape[1])
    assert lengths == [100, 200, 300, 300, 300], lengths
    assert _block_tags(buf.get()) == [2, 3, 4], _block_tags(buf.get())
    print("[OK] window grows then saturates at max_blocks (keeps most-recent)")


def test_first_block_sink():
    buf = VLEmbsRollingBuffer(RollingWindowConfig(max_blocks=3, keep_first_block=True))
    for tag in range(5):
        buf.append(_block(tag))
    win = buf.get()
    assert win.shape[1] == 300, win.shape
    # sink (block 0) + last 2 recent blocks (3, 4)
    assert _block_tags(win) == [0, 3, 4], _block_tags(win)
    print("[OK] keep_first_block retains sink + most-recent blocks")


def test_max_tokens_trim():
    buf = VLEmbsRollingBuffer(RollingWindowConfig(max_blocks=9, max_tokens=250))
    for tag in range(5):
        buf.append(_block(tag))
    win = buf.get()
    assert win.shape[1] == 250, win.shape
    # last 250 tokens of [0..4] blocks: last 50 of tag2, all tag3, all tag4
    assert win[0, 0, 0].item() == 2
    assert win[0, 50, 0].item() == 3
    assert win[0, 150, 0].item() == 4
    print("[OK] max_tokens trims oldest tokens to the causal cap")


def test_max_tokens_with_sink():
    buf = VLEmbsRollingBuffer(
        RollingWindowConfig(max_blocks=9, keep_first_block=True, max_tokens=250)
    )
    for tag in range(5):
        buf.append(_block(tag))
    win = buf.get()
    assert win.shape[1] == 250, win.shape
    # sink tag0 (100) + last 150 tokens of the rest (last 50 of tag3 + all tag4)
    assert win[0, 0, 0].item() == 0
    assert win[0, 100, 0].item() == 3
    assert win[0, 150, 0].item() == 4
    print("[OK] max_tokens preserves sink and trims the rest")


def test_reset():
    buf = VLEmbsRollingBuffer(RollingWindowConfig(max_blocks=2))
    buf.append(_block(0))
    buf.append(_block(1))
    buf.reset()
    assert buf.is_empty and buf.get() is None
    print("[OK] buffer reset clears blocks and sink")


class _MockBrain:
    def __init__(self):
        self.calls = 0

    def __call__(self, video_obs):
        tag = self.calls
        self.calls += 1
        return _block(tag)


class _MockCerebellum:
    """Records the (window_len, newest_block_tag) it saw at each re-plan."""

    def __init__(self, chunk_size, action_dim=3):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.seen = []

    def __call__(self, vl_embs, state):
        self.seen.append((vl_embs.shape[1], vl_embs[0, -1, 0].item()))
        return torch.zeros(1, self.chunk_size, self.action_dim)


def test_controller_rolling_and_freezing():
    # N=2 (brain every 2 re-plans), chunk=4, k=4 -> re-plan every 4 ticks.
    buf = VLEmbsRollingBuffer(RollingWindowConfig(max_blocks=3))
    brain = _MockBrain()
    cere = _MockCerebellum(chunk_size=4)
    ctrl = FastSlowController(
        brain, cere,
        FastSlowScheduleConfig(brain_refresh_interval=2, action_chunk_size=4, replan_interval=4),
        world_buffer=buf,
    )

    for t in range(16):  # re-plans at ticks 0,4,8,12 -> 4 re-plans
        ctrl.select_action(video_obs=None, state=torch.zeros(1, 1, 1))

    assert ctrl.replan_count == 4
    assert brain.calls == 2  # refresh at re-plan 0 and 2

    # seen windows: replan0 refresh->[tag0] len100; replan1 frozen len100;
    # replan2 refresh->[tag0,tag1] len200; replan3 frozen len200
    lens = [s[0] for s in cere.seen]
    newest = [s[1] for s in cere.seen]
    assert lens == [100, 100, 200, 200], lens
    assert newest == [0, 0, 1, 1], newest
    print("[OK] controller rolls window on refresh, freezes between refreshes")


def test_controller_saturation():
    # N=1 (brain every re-plan), chunk=4, k=4, max_blocks=3.
    buf = VLEmbsRollingBuffer(RollingWindowConfig(max_blocks=3))
    brain = _MockBrain()
    cere = _MockCerebellum(chunk_size=4)
    ctrl = FastSlowController(
        brain, cere,
        FastSlowScheduleConfig(brain_refresh_interval=1, action_chunk_size=4, replan_interval=4),
        world_buffer=buf,
    )
    for t in range(20):  # re-plans at 0,4,8,12,16 -> 5 refreshes
        ctrl.select_action(video_obs=None, state=torch.zeros(1, 1, 1))
    lens = [s[0] for s in cere.seen]
    newest = [s[1] for s in cere.seen]
    assert lens == [100, 200, 300, 300, 300], lens
    assert newest == [0, 1, 2, 3, 4], newest
    print("[OK] controller window saturates at max_blocks while newest keeps advancing")


def main() -> int:
    test_growth_and_saturation()
    test_first_block_sink()
    test_max_tokens_trim()
    test_max_tokens_with_sink()
    test_reset()
    test_controller_rolling_and_freezing()
    test_controller_saturation()
    print("All Fast-Slow WAM rolling-window buffer checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
