# Fast-Slow WAM

The ubiquitous language for the Fast–Slow World Action Model built on DreamZero:
a low-frequency video "brain" that produces a frozen world representation, and a
high-frequency action "cerebellum" that reads it to emit action chunks. This file
is a glossary only — no implementation details, no decisions (those live in `docs/adr/`).

## Language

### Systems

**Brain**:
The slow system — DreamZero's WAN video diffusion backbone (30 layers, 3072 dim).
Runs at low frequency and emits the world representation.
_Avoid_: slow model, WAN DiT (when referring to the role rather than the module)

**Cerebellum**:
The fast system — a lightweight, independently-weighted cross-attention
flow-matching action DiT. Runs at high frequency, reads the frozen world
representation plus real-time state, and emits an action chunk.
_Avoid_: action head, small DiT, action expert

### World representation

**vl_embs**:
The world representation the brain hands to the cerebellum — video-token hidden
states cloned from just before the brain's noise-prediction head. Shape
`[B, 1760, 5120]` per block for the released DreamZero-DROID checkpoint
(14B / Wan2.1-I2V-14B backbone: `dim=5120`, `seq_len = 2 * frame_seqlen = 1760`).
_Avoid_: latent, features, hidden states (unqualified)

**Rolling window**:
The concatenation of the most recent brain-refresh `vl_embs` blocks, aligned to
DreamZero's block-wise causal window. What the cerebellum actually consumes —
not a single block — so temporal context (dynamics, contact history) is retained.
_Avoid_: buffer contents, history

**Sink block**:
The very first `vl_embs` block, optionally retained permanently as an attention
sink, mirroring DreamZero's `action_to_first` mask edge.
_Avoid_: anchor, first frame

**Frozen latent**:
The world representation held constant between brain refreshes and reused by the
cerebellum every tick. "Freezing" is the reuse that makes the fast loop cheap.
_Avoid_: cached embedding, stale latent (reserve "stale" for the failure-mode discussion)

### Compression

**QFormer**:
A Perceiver-Resampler-style module that compresses the rolling window
`[B, L_window, 5120]` to a fixed `[B, K, 5120]` via learnable query tokens. Runs
once per brain refresh; its output is the frozen latent the cerebellum reads.
_Avoid_: resampler, compressor, pooler

**world_tokens**:
The `[B, K, 5120]` output of the QFormer — the fixed-size, frozen world
representation the cerebellum cross-attends to. Distinct from `vl_embs`: `vl_embs`
is the brain's raw / windowed output; `world_tokens` is the compressed thing the
cerebellum actually consumes as `encoder_hidden_states`.
_Avoid_: compressed vl_embs, cerebellum context, KV tokens

### Timing

**Execution tick**:
The highest-frequency clock — one emitted action per tick.

**Replan**:
The cerebellum re-running to produce a fresh action chunk, every `k` execution
ticks, using the latest state (receding horizon).
_Avoid_: re-inference, re-plan (hyphenated)

**Brain refresh**:
The brain re-running to produce fresh `vl_embs`, every `N` replans (`step % N`
gating). Between refreshes the latent is frozen.
_Avoid_: brain update, re-encode

**Receding horizon**:
Consuming only the first `k` steps of a chunk before replanning with fresh
state, rather than executing the whole chunk open-loop. What makes the
proprioceptive loop genuinely closed.
_Avoid_: partial rollout, MPC (unless referring to the general control concept)
