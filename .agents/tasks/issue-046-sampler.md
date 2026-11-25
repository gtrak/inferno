# I-046 — a real sampler: temperature, top-p, seeded, deterministic

## Why
Today the engine takes argmax over 248,320 logits. That is not a sampler and it cannot replay: the quality
gate, the acceptance criteria for speculation, and any user-facing serving all need a **seeded, reproducible
sampler**. Greedy stays as the `temperature = 0` case.

## Measured starting point
- lm_head rows: **248,320**; logits come back as bf16 today, so a full readback is **0.5 MB/token**.
- The decode budget at 262k is ~6.7 ms/token (`THEORY.md`, summed with the measured indexer). 0.5 MB /
  6.7 ms = **74 MB/s**, against 427 GB/s of HBM and 6.73 GiB/s of PCIe. So *for c1, a host-side sampler
  costs nothing measurable* — the skill's "keep sampling on the GPU" advice is a concurrency lever, and
  concurrency is explicitly not required. Record this with the arithmetic; do not build a GPU sampler now.

## Scope (30 min)
1. One sampler type in Rust (host, not server): `greedy | temperature | top-k | top-p`, with an explicit
   per-request `seed` and a stated RNG (no global state, no `thread_rng`).
2. Deterministic reduction order in top-p (sort by logit desc, tie-break by token id) so the same seed on
   the same logits gives the same token on any thread count.
3. Numerical care: probabilities in fp32 after a max-subtracted softmax; a documented refusal for
   `temperature < 0`, `top_p ∉ (0,1]`, `top_k = 0`.

## Acceptance (tests that can fail)
1. `temperature = 0` is **bit-identical to argmax** over a hostile logit vector (ties, -inf, ±0, huge
   magnitude).
2. Same seed ⇒ same token sequence, asserted over 1,000 draws; different seed ⇒ different sequence on at
   least one of them (a determinism test that cannot pass by returning a constant).
3. Distribution sanity against a **synthetic** logit vector with known probabilities: 20,000 draws via the
   seeded RNG, empirical frequencies within a stated band (state the band and how it was chosen), plus
   `temperature → 0` collapsing onto the argmax and a large temperature flattening the empirical
   distribution.
4. top-p truncation: with a vector whose top-2 probabilities are 0.90/0.09, `top_p = 0.5` never emits
   token 2 over 10,000 draws; `top_p = 0.99` does.

## Out of scope
Grammar/constraints, repetition penalties, any GPU kernel, any change to the quality gate's greedy path.
