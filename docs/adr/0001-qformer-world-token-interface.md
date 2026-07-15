# QFormer-compressed `world_tokens` as the cerebellum's world-representation interface

## Context

The cerebellum cross-attends to the brain's world representation. The reference
system (DiT4DiT) feeds the backbone's raw `hidden_states[-1]` straight into
cross-attention with **no compression** — its `num_target_vision_tokens=32`
config field is defined but never used. We deliberately deviate.

## Decision

Insert a Perceiver-Resampler-style **QFormer** (`WorldTokenizer`) that compresses
the rolling window `[B, L_window, 3072]` to a fixed `[B, K, 3072]` (`K=32`
default). This `world_tokens` tensor — not raw `vl_embs` — is what the cerebellum
consumes as `encoder_hidden_states`. The QFormer runs **once per brain refresh**;
its output is the frozen latent reused every execution tick.

## Consequences

- The trained cerebellum interface is `world_tokens`, so the QFormer must be
  trained **jointly** with the cerebellum in P3 — adding it later means retraining.
- Training-time window distribution must match serve-time (multi-block rolling
  window), or the QFormer sees an out-of-distribution input at deploy.
- A no-QFormer degenerate path (cerebellum on raw windowed `vl_embs`) is retained
  for ablation (§6 Q1).

## Considered alternatives

- **Raw hidden states (DiT4DiT's approach)** — no compression; simpler but the
  cerebellum cross-attn cost and cache size grow with the window (~900+ tokens),
  and there is no fixed-size frozen latent. Kept only as an ablation baseline.
- **Parameter-free pooling** — zero params, but cannot learn which tokens matter
  for action and typically loses accuracy.
- **QFormer per execution tick** — wasteful: the world representation is frozen
  between refreshes, so recompressing every tick re-does identical work.
