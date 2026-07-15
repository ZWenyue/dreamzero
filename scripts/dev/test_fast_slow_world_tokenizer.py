"""Fast-Slow WAM WorldTokenizer (QFormer) forward + integration test.

Verifies the QFormer that compresses the rolling ``vl_embs`` window to a fixed
number of ``world_tokens`` (§4.2 / ADR-0001), with random weights (no training):

  - fixed [B, K, D] output regardless of window length (variable L_window, no padding);
  - block-index embedding actually changes the output (temporal encoding is live)
    and the sink path uses a distinct index;
  - gradients flow into the query tokens + block-index embedding when composed with
    the cerebellum loss (so the two can be trained jointly in P3);
  - end-to-end dims align: WorldTokenizer -> FastCerebellum.predict_action -> action chunk;
  - inside the controller the window is compressed once per brain refresh and the
    resulting world_tokens are frozen (fixed shape) between refreshes.

Run (torch + diffusers required; CPU is fine, GPU exercises the real dtype path):

    python scripts/dev/test_fast_slow_world_tokenizer.py --device cpu
    python scripts/dev/test_fast_slow_world_tokenizer.py --device cuda
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastSlowScheduleConfig,
    RollingWindowConfig,
    VLEmbsRollingBuffer,
    WorldTokenizer,
    WorldTokenizerConfig,
    build_fast_slow_controller,
    build_fast_cerebellum,
    build_world_tokenizer,
)
from groot.vla.model.dreamzero.action_head.fast_cerebellum.async_scheduler import (
    FastSlowController,
)

D = 5120  # WAN DiT hidden dim (DROID-14B: = vl_embs / world_tokens last dim = cerebellum cross_attention_dim)
L = 1760  # tokens per DreamZero image block (2 * frame_seqlen = 2 * 880)
K = 32    # world_tokens


def _block(batch: int, tag: float, device, dtype) -> torch.Tensor:
    return torch.full((batch, L, D), tag, device=device, dtype=dtype)


def test_fixed_output_variable_window(device, dtype):
    tok = build_world_tokenizer(WorldTokenizerConfig(world_dim=D, num_query_tokens=K, max_blocks=9)).to(device, dtype)
    tok.eval()
    with torch.no_grad():
        for n_blocks in (1, 2, 5, 9):
            blocks = [_block(2, float(i), device, dtype) for i in range(n_blocks)]
            out = tok(blocks, has_sink=False)
            assert out.shape == (2, K, D), (n_blocks, tuple(out.shape))
    print("[OK] fixed [B, K, D] world_tokens for window lengths 1/2/5/9 (no padding)")


def test_block_index_matters(device, dtype):
    cfg = WorldTokenizerConfig(world_dim=D, num_query_tokens=K, max_blocks=9, add_block_index=True)
    tok = build_world_tokenizer(cfg).to(device, dtype)
    tok.eval()
    blocks = [_block(1, float(i), device, dtype) for i in range(3)]
    with torch.no_grad():
        out_ordered = tok(blocks, has_sink=False)
        out_reversed = tok(list(reversed(blocks)), has_sink=False)
        out_sink = tok(blocks, has_sink=True)
    # Reordering blocks must change the compressed representation (temporal order is encoded).
    assert not torch.allclose(out_ordered, out_reversed), "block order had no effect"
    # The sink path tags block 0 with a dedicated index -> different from recency indexing.
    assert not torch.allclose(out_ordered, out_sink), "sink index had no effect"
    print("[OK] block-index embedding encodes temporal order; sink uses a distinct index")


def test_no_block_index_is_order_invariant(device, dtype):
    cfg = WorldTokenizerConfig(world_dim=D, num_query_tokens=K, max_blocks=9, add_block_index=False)
    tok = build_world_tokenizer(cfg).to(device, dtype)
    tok.eval()
    # With constant-valued blocks and no block index, reordering identical-content
    # blocks cannot change the concatenation -> output invariant (sanity of the knob).
    b = _block(1, 7.0, device, dtype)
    with torch.no_grad():
        o1 = tok([b, b, b], has_sink=False)
        o2 = tok([b, b], has_sink=False)
    assert o1.shape == o2.shape == (1, K, D)
    assert torch.allclose(o1, o2, atol=1e-4), "identical-content windows should compress alike"
    print("[OK] add_block_index=False disables temporal tagging (ablation knob works)")


def test_gradients_flow_joint(device, dtype):
    # Compose WorldTokenizer + FastCerebellum and backprop the cerebellum loss;
    # both modules must receive gradient (they are trained jointly in P3).
    tok = build_world_tokenizer(WorldTokenizerConfig(world_dim=D, num_query_tokens=K)).to(device, dtype)
    cere = build_fast_cerebellum().to(device, dtype)
    tok.train(); cere.train()

    blocks = [torch.randn(2, L, D, device=device, dtype=dtype) for _ in range(3)]
    world_tokens = tok(blocks, has_sink=True)  # [2, K, D]

    actions = torch.randn(2, cere.action_horizon, cere.action_dim, device=device, dtype=dtype)
    action_mask = torch.ones_like(actions)
    state = torch.randn(2, 1, cere.config.state_dim, device=device, dtype=dtype)

    loss = cere(world_tokens, actions, action_mask, state)
    loss.backward()

    assert tok.query_tokens.grad is not None and tok.query_tokens.grad.abs().sum() > 0, "no grad on query tokens"
    assert (
        tok.block_index_embedding.weight.grad is not None
        and tok.block_index_embedding.weight.grad.abs().sum() > 0
    ), "no grad on block-index embedding"
    print(f"[OK] gradients flow into QFormer (query + block-index) via cerebellum loss (loss={loss.item():.4f})")


def test_end_to_end_predict(device, dtype):
    tok = build_world_tokenizer(WorldTokenizerConfig(world_dim=D, num_query_tokens=K)).to(device, dtype)
    cere = build_fast_cerebellum().to(device, dtype)
    tok.eval(); cere.eval()
    blocks = [torch.randn(1, L, D, device=device, dtype=dtype) for _ in range(4)]
    with torch.no_grad():
        world_tokens = tok(blocks, has_sink=True)
        state = torch.randn(1, 1, cere.config.state_dim, device=device, dtype=dtype)
        action = cere.predict_action(world_tokens, state)
    assert world_tokens.shape == (1, K, D), tuple(world_tokens.shape)
    assert action.shape == (1, cere.action_horizon, cere.action_dim), tuple(action.shape)
    print(f"[OK] end-to-end: window -> world_tokens {tuple(world_tokens.shape)} -> action {tuple(action.shape)}")


class _MockBrain:
    def __init__(self, device, dtype):
        self.calls = 0
        self.device = device
        self.dtype = dtype

    def __call__(self, video_obs):
        tag = float(self.calls)
        self.calls += 1
        return _block(1, tag, self.device, self.dtype)


class _RecordingCerebellum:
    """Records the shape of the world representation it is handed each re-plan."""

    def __init__(self, chunk_size, action_dim=8, device="cpu", dtype=torch.float32):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.device = device
        self.dtype = dtype
        self.seen_shapes = []

    def __call__(self, vl_embs, state):
        self.seen_shapes.append(tuple(vl_embs.shape))
        return torch.zeros(1, self.chunk_size, self.action_dim, device=self.device, dtype=self.dtype)


def test_controller_compresses_per_refresh(device, dtype):
    buf = VLEmbsRollingBuffer(RollingWindowConfig(max_blocks=3, keep_first_block=True))
    tok = build_world_tokenizer(WorldTokenizerConfig(world_dim=D, num_query_tokens=K, max_blocks=3)).to(device, dtype)
    tok.eval()
    brain = _MockBrain(device, dtype)
    cere = _RecordingCerebellum(chunk_size=4, device=device, dtype=dtype)

    with torch.no_grad():
        ctrl = build_fast_slow_controller(
            brain_encode=brain,
            cerebellum=cere,
            brain_refresh_interval=2,   # N=2
            replan_interval=4,          # k=4
            action_chunk_size=4,
            world_buffer=buf,
            world_tokenizer=tok,
        )
        for _ in range(16):  # re-plans at ticks 0,4,8,12
            ctrl.select_action(video_obs=None, state=torch.zeros(1, 1, 8, device=device, dtype=dtype))

    assert ctrl.replan_count == 4, ctrl.replan_count
    assert brain.calls == 2, brain.calls
    # Every world representation the cerebellum sees is the fixed [1, K, D],
    # regardless of how many blocks are in the window -> QFormer did its job.
    assert all(s == (1, K, D) for s in cere.seen_shapes), cere.seen_shapes
    print(f"[OK] controller feeds fixed world_tokens {(1, K, D)} every re-plan (compressed per refresh)")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        device = torch.device("cpu")
        dtype = torch.float32
    print(f"Running WorldTokenizer checks on device={device}, dtype={dtype}")

    torch.manual_seed(0)
    test_fixed_output_variable_window(device, dtype)
    test_block_index_matters(device, dtype)
    test_no_block_index_is_order_invariant(device, dtype)
    test_gradients_flow_joint(device, dtype)
    test_end_to_end_predict(device, dtype)
    test_controller_compresses_per_refresh(device, dtype)
    print("All Fast-Slow WAM WorldTokenizer (QFormer) checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
