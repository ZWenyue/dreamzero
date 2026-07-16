"""Fast-Slow WAM asynchronous scheduler (P4 core) CPU unit test.

Verifies the frequency-gated orchestration logic without any GPU or training:
  - brain (slow) refreshes only every N cerebellum re-plans (step%N gating);
  - vl_embs is frozen / reused between refreshes (latent residency);
  - the cerebellum re-plans every k execution ticks with the *latest* state
    (receding horizon), and state freshness is preserved;
  - action chunk slices are returned in order, one per execution tick.

Also runs a smoke test wiring the *real* (randomly-initialized) FastCerebellum
into the controller on CPU.

Run (in an env with torch; CPU is fine):

    python scripts/dev/test_fast_slow_scheduler.py
"""

from __future__ import annotations

import math
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastCerebellumConfig,
    FastSlowController,
    FastSlowScheduleConfig,
    build_fast_cerebellum,
    build_fast_slow_controller,
)


class MockBrain:
    """Returns a vl_embs tensor stamped with an incrementing refresh id, so a
    consumer can tell whether the latent was refreshed or frozen."""

    def __init__(self):
        self.calls = 0

    def __call__(self, video_obs):
        tag = float(self.calls)
        self.calls += 1
        return torch.full((1, 4, 4), tag)


class MockCerebellum:
    """Records (vl_embs_tag, state_tag) at every re-plan and returns a chunk
    whose per-step marker is the step index (to check slice ordering)."""

    def __init__(self, chunk_size, action_dim=3):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.seen = []  # list of (vl_tag, state_tag)

    def __call__(self, vl_embs, state):
        vl_tag = float(vl_embs[0, 0, 0].item())
        state_tag = float(state[0, 0, 0].item())
        self.seen.append((vl_tag, state_tag))
        markers = torch.arange(self.chunk_size, dtype=torch.float32)
        return markers.reshape(1, self.chunk_size, 1).repeat(1, 1, self.action_dim)


def _run(controller: FastSlowController, num_ticks: int):
    """Drive the controller for num_ticks; state is tagged with the tick index."""
    actions = []
    for t in range(num_ticks):
        video_obs = t  # content ignored by MockBrain; it stamps its own id
        state = torch.full((1, 1, 1), float(t))
        action = controller.select_action(video_obs, state)
        actions.append(action)
    return actions


def _expected_replans(num_ticks: int, k: int) -> int:
    return math.ceil(num_ticks / k)


def _expected_brain_calls(num_replans: int, n: int) -> int:
    # refresh at re-plan indices 0, N, 2N, ...
    return (num_replans + n - 1) // n


def test_gating_and_freezing():
    # N=2, chunk=4, k=4 (full open-loop chunk, brain every 2 re-plans)
    cfg = FastSlowScheduleConfig(brain_refresh_interval=2, action_chunk_size=4, replan_interval=4)
    brain = MockBrain()
    cere = MockCerebellum(chunk_size=4)
    ctrl = FastSlowController(brain, cere, cfg)

    num_ticks = 12
    actions = _run(ctrl, num_ticks)

    num_replans = _expected_replans(num_ticks, cfg.replan_interval)  # 3
    assert ctrl.replan_count == num_replans == 3
    assert ctrl.cerebellum_calls == num_replans == 3
    assert brain.calls == _expected_brain_calls(num_replans, 2) == 2, brain.calls

    # vl_embs tags seen by cerebellum: replan0 -> id0, replan1 -> frozen id0, replan2 -> id1
    vl_tags = [s[0] for s in cere.seen]
    assert vl_tags == [0.0, 0.0, 1.0], vl_tags

    # state freshness: re-plans happen at ticks 0, 4, 8 -> state tags 0,4,8
    state_tags = [s[1] for s in cere.seen]
    assert state_tags == [0.0, 4.0, 8.0], state_tags

    # slice ordering: within each chunk the marker equals ptr index 0..3
    flat = [a[0, 0].item() for a in actions]
    assert flat == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3], flat
    print("[OK] gating + latent freezing + state freshness (N=2, chunk=4, k=4)")


def test_receding_horizon():
    # N=1, chunk=8, k=2 -> re-plan every 2 ticks with fresh state; brain every re-plan
    cfg = FastSlowScheduleConfig(brain_refresh_interval=1, action_chunk_size=8, replan_interval=2)
    brain = MockBrain()
    cere = MockCerebellum(chunk_size=8)
    ctrl = FastSlowController(brain, cere, cfg)

    num_ticks = 8
    actions = _run(ctrl, num_ticks)

    num_replans = _expected_replans(num_ticks, 2)  # 4
    assert ctrl.replan_count == num_replans == 4
    assert ctrl.cerebellum_calls == 4
    assert brain.calls == 4  # N=1: refresh every re-plan

    # state fresh at ticks 0,2,4,6
    state_tags = [s[1] for s in cere.seen]
    assert state_tags == [0.0, 2.0, 4.0, 6.0], state_tags

    # only first k=2 steps of each 8-chunk are consumed -> markers 0,1 repeated
    flat = [a[0, 0].item() for a in actions]
    assert flat == [0, 1, 0, 1, 0, 1, 0, 1], flat
    print("[OK] receding-horizon re-planning (N=1, chunk=8, k=2)")


def test_full_stale():
    # N=4, chunk=4, k=4 -> brain very stale
    cfg = FastSlowScheduleConfig(brain_refresh_interval=4, action_chunk_size=4, replan_interval=4)
    brain = MockBrain()
    cere = MockCerebellum(chunk_size=4)
    ctrl = FastSlowController(brain, cere, cfg)

    _run(ctrl, 32)
    num_replans = _expected_replans(32, 4)  # 8
    assert ctrl.replan_count == 8
    assert brain.calls == _expected_brain_calls(8, 4) == 2, brain.calls
    vl_tags = [s[0] for s in cere.seen]
    assert vl_tags == [0, 0, 0, 0, 1, 1, 1, 1], vl_tags
    print("[OK] stale-latent reuse over N=4 re-plans")


def test_frequency_summary():
    cfg = FastSlowScheduleConfig(brain_refresh_interval=2, action_chunk_size=8, replan_interval=2)
    freqs = cfg.frequency_summary(execution_hz=30.0)
    assert freqs["cerebellum_hz"] == 15.0
    assert freqs["brain_hz"] == 7.5
    print(f"[OK] frequency summary @30Hz -> {freqs}")


def test_config_validation():
    for bad in [
        dict(replan_interval=0, action_chunk_size=4),
        dict(replan_interval=5, action_chunk_size=4),
        dict(brain_refresh_interval=0),
    ]:
        try:
            FastSlowScheduleConfig(**bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")
    print("[OK] config validation rejects invalid k / N")


def test_reset():
    cfg = FastSlowScheduleConfig(brain_refresh_interval=1, action_chunk_size=4, replan_interval=4)
    ctrl = FastSlowController(MockBrain(), MockCerebellum(chunk_size=4), cfg)
    _run(ctrl, 8)
    ctrl.reset()
    assert ctrl.tick == 0 and ctrl.brain_calls == 0 and ctrl.replan_count == 0
    assert ctrl.vl_embs is None
    print("[OK] reset clears controller state")


def test_real_cerebellum_smoke():
    torch.manual_seed(0)
    # Match DreamZero-DROID 14B defaults: cross_attn dim=5120, padded action/state.
    cere = build_fast_cerebellum(
        FastCerebellumConfig(
            action_model_type="DiT-B",
            action_dim=32,
            state_dim=64,
            action_horizon=4,
            num_inference_timesteps=2,
        )
    ).eval()

    def brain_encode(video_obs):
        return torch.randn(1, 100, 5120)

    ctrl = build_fast_slow_controller(
        brain_encode=brain_encode, cerebellum=cere,
        brain_refresh_interval=2, replan_interval=2, action_chunk_size=4,
    )

    num_ticks = 6
    for t in range(num_ticks):
        state = torch.randn(1, 1, 64)
        action = ctrl.select_action(video_obs=None, state=state)
        assert tuple(action.shape) == (1, 32), action.shape
        assert torch.isfinite(action).all()

    # 6 ticks, k=2 -> 3 re-plans; N=2 -> brain called at re-plan 0 and 2 -> 2 calls
    assert ctrl.replan_count == 3, ctrl.replan_count
    assert ctrl.cerebellum_calls == 3
    assert ctrl.brain_calls == 2, ctrl.brain_calls
    print("[OK] real FastCerebellum wired into controller (CPU smoke)")


def main() -> int:
    test_gating_and_freezing()
    test_receding_horizon()
    test_full_stale()
    test_frequency_summary()
    test_config_validation()
    test_reset()
    test_real_cerebellum_smoke()
    print("All Fast-Slow WAM scheduler (P4 core) checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
