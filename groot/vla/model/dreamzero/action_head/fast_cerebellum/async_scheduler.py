"""Fast-Slow WAM asynchronous frequency-gated scheduler (P4 core).

This is the pure orchestration layer that lets the slow "brain" (WAN video DiT)
and the fast "cerebellum" (cross-attention flow-matching action DiT) run at
different frequencies, following OpenHelix-style gating + latent residency and
the receding-horizon caveat from the proposal (§4.4).

It is deliberately decoupled from the heavy models and the serving stack: the
brain and cerebellum are injected as callables, so the scheduling logic can be
unit-tested on CPU (or with pure-python mocks) without training or a big GPU.

Three clocks
------------
- **execution tick** (highest freq): one executed action per tick, consumed by
  the robot control loop.
- **cerebellum re-plan**: every ``replan_interval`` (=k) execution ticks the
  cerebellum re-runs with the *latest* ``state`` (receding horizon). Only the
  first k actions of each predicted chunk are executed before the next re-plan.
  ``k == action_chunk_size`` degenerates to full open-loop chunk execution.
- **brain refresh**: every ``brain_refresh_interval`` (=N) cerebellum re-plans
  the brain re-encodes the video observation into a fresh ``vl_embs``. Between
  refreshes ``vl_embs`` is frozen and reused (latent residency).

Resulting rates (given execution rate f):
    cerebellum_hz = f / k
    brain_hz      = f / (k * N)

Wiring into serving (later, needs GPU): call ``select_action(video_obs, state)``
once per control tick inside ``serve_dreamzero_wan22.py::infer`` (or drive it at
the action-chunk granularity), passing the freshest proprioceptive ``state``
each tick and the current video observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from .world_buffer import VLEmbsRollingBuffer

# A brain encoder maps a video observation to a world-representation latent
# (``vl_embs``). A cerebellum predictor maps (vl_embs, state) to an action chunk
# of shape [B, action_chunk_size, action_dim].
WorldEncoder = Callable[[Any], Any]
ActionPredictor = Callable[[Any, Any], Any]
# A world tokenizer (QFormer) maps the buffer's list of retained blocks to the
# fixed-size frozen ``world_tokens`` the cerebellum consumes. Injected as a plain
# callable so this orchestration layer stays free of torch/diffusers deps.
WorldTokenizerFn = Callable[[Any], Any]


@dataclass
class FastSlowScheduleConfig:
    """Frequency-decoupling schedule for Fast-Slow WAM."""

    brain_refresh_interval: int = 1   # N: brain refreshes every N cerebellum re-plans
    action_chunk_size: int = 24       # length of a cerebellum-predicted chunk
    replan_interval: int = 24         # k: execute k steps per cerebellum re-plan (1 <= k <= chunk)

    def __post_init__(self) -> None:
        if self.brain_refresh_interval < 1:
            raise ValueError("brain_refresh_interval (N) must be >= 1")
        if self.action_chunk_size < 1:
            raise ValueError("action_chunk_size must be >= 1")
        if not (1 <= self.replan_interval <= self.action_chunk_size):
            raise ValueError(
                "replan_interval (k) must satisfy 1 <= k <= action_chunk_size "
                f"(got k={self.replan_interval}, chunk={self.action_chunk_size})"
            )

    def frequency_summary(self, execution_hz: float) -> dict[str, float]:
        """Rates of each subsystem given a target execution rate (Hz)."""
        return {
            "execution_hz": execution_hz,
            "cerebellum_hz": execution_hz / self.replan_interval,
            "brain_hz": execution_hz / (self.replan_interval * self.brain_refresh_interval),
        }


class FastSlowController:
    """Event-driven controller: one ``select_action`` call per execution tick.

    ``brain_encode(video_obs) -> vl_embs`` and
    ``cerebellum_predict(vl_embs, state) -> action_chunk`` are injected.
    ``action_chunk`` is expected to be indexable along a time axis at ``dim=1``
    (shape ``[B, action_chunk_size, action_dim]``); ``select_action`` returns a
    single-step slice ``action_chunk[:, ptr]``.
    """

    def __init__(
        self,
        brain_encode: WorldEncoder,
        cerebellum_predict: ActionPredictor,
        config: Optional[FastSlowScheduleConfig] = None,
        world_buffer: "Optional[VLEmbsRollingBuffer]" = None,
        world_tokenizer: Optional[WorldTokenizerFn] = None,
    ) -> None:
        self.brain_encode = brain_encode
        self.cerebellum_predict = cerebellum_predict
        self.config = config or FastSlowScheduleConfig()
        # Optional rolling-window buffer (§4.2): when provided, each brain
        # refresh appends the new block and the cerebellum consumes the rolling
        # window of recent video blocks instead of a single block.
        self.world_buffer = world_buffer
        # Optional QFormer (ADR-0001): when provided, the retained blocks are
        # compressed to fixed ``world_tokens`` once per brain refresh; the result
        # is the frozen latent reused every tick. Requires a world_buffer.
        self.world_tokenizer = world_tokenizer
        if world_tokenizer is not None and world_buffer is None:
            raise ValueError("world_tokenizer requires a world_buffer to source blocks from")
        self.reset()

    def reset(self) -> None:
        self._vl_embs: Any = None
        self._chunk: Any = None
        self._ptr: int = 0
        self._steps_since_replan: int = 0
        self._replan_count: int = 0
        # Observability counters (handy for tests + the paper's frequency table).
        self.tick: int = 0
        self.brain_calls: int = 0
        self.cerebellum_calls: int = 0
        if self.world_buffer is not None:
            self.world_buffer.reset()

    @property
    def replan_count(self) -> int:
        return self._replan_count

    @property
    def vl_embs(self) -> Any:
        """The currently-resident (possibly stale) world latent."""
        return self._vl_embs

    def _needs_replan(self) -> bool:
        return (
            self._chunk is None
            or self._steps_since_replan >= self.config.replan_interval
            or self._ptr >= self.config.action_chunk_size
        )

    def select_action(self, video_obs: Any, state: Any) -> Any:
        """Return the action for the current execution tick.

        - ``video_obs`` is only consumed by the brain on a refresh tick; on
          non-refresh ticks the frozen ``vl_embs`` is reused.
        - ``state`` is consumed by the cerebellum on every re-plan (receding
          horizon), keeping the proprioceptive loop closed even while the visual
          world latent is stale.
        """
        if self._needs_replan():
            # Slow brain: gated refresh (latent residency between refreshes).
            if self._replan_count % self.config.brain_refresh_interval == 0:
                block = self.brain_encode(video_obs)
                if self.world_buffer is not None:
                    # Rolling window (§4.2): append the new block, feed the window.
                    self.world_buffer.append(block)
                    if self.world_tokenizer is not None:
                        # QFormer (ADR-0001): compress the window to frozen
                        # world_tokens once per refresh; the cerebellum reads these.
                        self._vl_embs = self.world_tokenizer(self.world_buffer.get_blocks())
                    else:
                        self._vl_embs = self.world_buffer.get()
                else:
                    self._vl_embs = block
                self.brain_calls += 1
            # Fast cerebellum: always re-plans with the latest state.
            self._chunk = self.cerebellum_predict(self._vl_embs, state)
            self.cerebellum_calls += 1
            self._ptr = 0
            self._steps_since_replan = 0
            self._replan_count += 1

        action = self._chunk[:, self._ptr]
        self._ptr += 1
        self._steps_since_replan += 1
        self.tick += 1
        return action


def build_fast_slow_controller(
    brain_encode: WorldEncoder,
    cerebellum: Any,
    brain_refresh_interval: int = 1,
    replan_interval: Optional[int] = None,
    action_chunk_size: Optional[int] = None,
    world_buffer: "Optional[VLEmbsRollingBuffer]" = None,
    world_tokenizer: "Optional[Any]" = None,
) -> FastSlowController:
    """Convenience factory.

    ``cerebellum`` is a ``FastCerebellum`` (or anything exposing
    ``predict_action`` and ``action_horizon``). ``action_chunk_size`` defaults
    to the cerebellum's ``action_horizon``; ``replan_interval`` defaults to the
    full chunk (open-loop) unless overridden. Pass ``world_buffer`` to feed the
    cerebellum a rolling window of recent video blocks (§4.2). Pass
    ``world_tokenizer`` (a ``WorldTokenizer`` module, or any callable with the
    same ``(blocks, has_sink=...)`` signature) to compress the window to fixed
    ``world_tokens`` per brain refresh (ADR-0001); it is adapted to a
    ``(blocks) -> tokens`` closure that fixes ``has_sink`` from the buffer.
    """
    chunk = action_chunk_size
    if chunk is None:
        chunk = getattr(cerebellum, "action_horizon", None)
        if chunk is None:
            raise ValueError(
                "action_chunk_size must be provided when cerebellum has no `action_horizon`"
            )
    k = replan_interval if replan_interval is not None else chunk
    config = FastSlowScheduleConfig(
        brain_refresh_interval=brain_refresh_interval,
        action_chunk_size=chunk,
        replan_interval=k,
    )
    predict = getattr(cerebellum, "predict_action", cerebellum)

    tokenizer_fn: Optional[WorldTokenizerFn] = None
    if world_tokenizer is not None:
        if world_buffer is None:
            raise ValueError("world_tokenizer requires a world_buffer")
        has_sink = bool(getattr(world_buffer.config, "keep_first_block", False))
        tokenizer_fn = lambda blocks: world_tokenizer(blocks, has_sink=has_sink)  # noqa: E731

    return FastSlowController(
        brain_encode, predict, config, world_buffer=world_buffer, world_tokenizer=tokenizer_fn
    )
