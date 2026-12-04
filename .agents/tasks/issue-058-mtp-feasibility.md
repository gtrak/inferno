# I-058a — MTP feasibility from the checkpoint's own tensors (CPU-only, no GPU, no build)

## Why now
The skill ranks speculative decoding **#3**, after graphs, and the user's bar needs ~90 tok/s base × ~1.6 to reach 150. MTP is the only multiplier past the
byte floor. This lane answers "is it worth building" without touching the GPU.

## What is already known (measured or read from the checkpoint)
- **3,101 `mtp.*` tensors**: `fc_embedding.weight`, `fc_hidden.weight`, a top-level `hyper_connection_mixer`, then **one full layer** with
  `self_attn` (+ indexer), `mlp` with **512 experts** and a shared expert, and the same hyper-connection blocks as a main layer.
- **Resident 2.698 GB.** Do **not** divide this by a step: only top-10 of 512 experts are read per token. The per-token figure is ≈ **55.6 MB = 1.5 %** of the
  3.74 GB target step (a main layer's per-token cost is 77.9 MB, and 3.74 GB/48 layers = 77.9 MB, which is the calibration that this is consistent).
- Target step: **77.500 ms/token**, kernels 42.27 ms, fetch 33.4 ms (268.2 MB, 17.5 exposed), per-layer route readback 540–630 µs.

## Questions to answer, with the checkpoint as evidence
1. **Depth.** Is the head one layer applied repeatedly (k>1 possible, weights shared) or a single step (k=1 only)? Say which the tensor list implies, and cite it.
2. **Sharing.** What does the draft reuse from the target, and what is duplicated? In particular `fc_embedding` (248,320 × 2560 is ~half the head's resident
   bytes) against `embed_tokens`, and whether the draft's logits come from the target's row-split `lm_head`.
3. **Exact per-token bytes of a draft pass**, built from the shapes, and the resulting **multiplier table** for k=1 at acceptance 30/50/70/85 %.
4. **The serial cost.** A draft pass adds a second sequential pass: its own route readback (~0.6 ms/layer), its own **cold** expert fetches (~25 MB ≈ 3 ms on
   one link), its own launches. Estimate the added step latency from measured components and say which are measured and which are inferred.
5. **Loader readiness.** Do we already load `mtp.*` (manifest counts them)? Does anything refuse them? What would binding one extra layer cost in the arena,
   per the `CARVE`/budget machinery, at 4,096 and at 262,144?
6. **Acceptance is NOT VERIFIED here.** Propose the measurement (target-model verify pass, which exists), with the metric and the pass criterion. Do not guess
   a number.

## Deliverables
- `.agents/design/mtp-feasibility.md` — the tensor census, the byte table, the multiplier table now vs after the levers in flight, the serial cost, and the
  acceptance measurement plan with its criterion.
- Updated `.agents/tasks/issue-058-mtp.md` with the implementation shape the census implies (K configurable, verify must use decode-style attention, sampling
  stays on the GPU).

## Hard constraints (a measurement is running on card 0)
- **No GPU use at all.** No `perfbench`, no tests, no `zig build test`, no `nvidia-smi` sweeps.
- **No `cargo`/`zig` build** — the sibling lane is attributing **host** time; a compile would move the number being measured.
- Read-only on the checkpoint (header reads only). Write only the two documents above.
- **Every byte number states whether it is resident or per token.** That distinction produced a wrong conclusion in this very analysis one minute ago.
- Preserve as `/tmp/laneBV-mtp.patch`; do not commit.

## OUTCOME (stage 67, lane BV) — superseded by the census, kept for the record
The brief's **55.6 MB per token was wrong by 15.6x**: it was a per-rank figure with the head omitted. A real k=1 draft pass is **866,987,376 B per token**
(23.2 % of the step), and **73.4 % of it is the second read of the shared FP8 `lm_head`**. k=1 multiplier 0.83/0.95/1.08/1.18 at 30/50/70/85 % acceptance,
hard ceiling **1.27x**. A restricted 32k draft vocabulary cuts the pass to 314.3 MB.

See `.agents/design/mtp-feasibility.md` and `.agents/tasks/issue-058-mtp.md`. Do not start implementation on this brief's arithmetic.
