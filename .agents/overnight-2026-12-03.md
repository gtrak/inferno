# Overnight plan — 2026-12-03 (written before the user went to bed)

## Where the campaign is at handoff
- **Decode: 93.8 ms/token steady (10.6 tok/s), 5.85 J/token.** Prefill: **19.5 ms/token** (448-chunk), 1.18-1.63 J/token.
- **The expert term is a FETCH term, not a compute term** (stage 59): 12,756 slabs = 35.3 GB per 8.8 s chunk at 6.7 GB/s; MoE lap 7.0 s of the
  8.8 s chunk on both sides. The grouped in-place MMA delivered **9.8x on that term and 1.6 % on the chunk** — it became **energy** (−27.8 % J/token),
  not wall, because removing compute exposed the copy it was hiding behind.
- **No repack exists anywhere.** The MMA reads the checkpoint's packed slab in place (bit-identical), so the fragment-slot / fragment-GEMV /
  disk-artifact branch is closed permanently.
- **W4A4 is measured and NOT accepted**: KL 1.3526e-1 vs 6.7696e-2, natural 7/10 vs 8/10, for +1.6 % wall. `INFERNO_GROUPED_PREFILL` stays OFF.

## Queue for the night (one GPU lane at a time; one CPU lane may run beside it)
0. **I-081 — ATTENTION: micro-batch `attend()` so the existing 16-row MMA path fires** (GPU). **Promoted to first by I-080.** `attend()` launches
   `rows = 1`, so `prefillUsesMma` (needs ≥8) never fires: **5,376 warp-scalar launches per 448 chunk**, 1.129 s = 11.2 % of the chunk, at 0.184 ms
   per (row, layer). Same class as I-065's batch-1 bug; the 16-row MMA path already exists and is unused. Worth 3–10x on that term.
   **Chunk growth is NOT the next lane** (see the I-080 pricing below).

1. **RAISE THE CHUNK — now known to be blocked, kept for the record.** I-080 priced it: `prefill_logits_at` refuses any chunk above `limits.chunk_tokens`, and the
   plan derives 448, so the curve can only be walked downward today. Make the budget derivable with VRAM accounting, behind an env knob, default
   unchanged; measure 448 / 512 / 768 / 1024 / 2048 with fetch bytes/token, wall, J/token and the VRAM cost per step. Predicts: expert bytes/token
   falls as `slabs(c) × 0.92 MB / c` until saturation. **This is the lever stage 59 identified.**
2. **I-082 — the decode carry-over** (GPU). Grouped prefill leaves the pool holding a different slab set, so the next decode burst starts with
   4,213 -> 4,620 cold slabs and 93.84 -> 98.35 ms/token (+4.8 %) with a byte-identical launch profile. Fix residency handoff; assert 93.8 ms and
   4,213 after a grouped prefill.
3. **I-079 part 2 — the ABI derives itself** (CPU). Comptime `@typeInfo` walk emitting the Rust declarations plus the mirrored Zig assertions, with a
   gate step that regenerates and diffs. 27 `extern struct`s, 21 hand-written `offset_of!` sites, both sides derived from one walk.
4. **Then, by finding**: if attention is the wall at large chunks (12 full layers see 36x more keys per token at 16,384), tensor-core/FP8 attention
   tiling; else FP8 dense part 2 (`gemv_fp8_rows`) for the ~5.4 GB of VRAM the pool needs.

## Standing rules for the night (no user decision needed)
- **One measuring lane at a time.** The gate is a GPU consumer: never run `tools/gate.sh` beside a measurement — that mistake cost a false revert.
- **Nothing is written to disk.** No repack, no converted artifact, no checkpoint modification.
- **No default-path numerics change.** Every experiment is behind an env knob, off by default.
- **No quality trade is taken.** W4A4, FP8 dense and anything else that moves ids or KL is measured and reported, never enabled.
- **Merge only after I run the gate myself on a quiet box**, and re-verify any claim whose evidence came from a contended box.
- Stop conditions: a lane that needs > 2 GB of download, > 15 min of disk writing, or a user decision parks itself and says so in `.agents/run-log.md`.

---

# Standing instruction (user, before bed): **do not stop when the queue empties — keep going.**

The four-item queue above is the *first* pass, not the night. Rules from here on:
1. **A GPU lane is always running until the user returns.** When one reports, dispatch the next from the backlog below; never end a turn with the
   cards idle while work remains. A measuring lane alone on the box; the gate is serialised with it.
2. **A CPU-only lane may run beside it** (no GPU allocation, no `zig build test`), because that costs no measurement.
3. Order by **expected wall-clock gain per lane**, ties broken by risk (quality trades last, and never taken).
4. **Write a status snapshot into `.agents/run-log.md` every ~3 stages**: what landed, what was refuted, what is next. The morning should be
   readable without replaying the night.
5. If a lane's result closes a branch, **say so and re-rank** — the backlog is not a to-do list to grind through, it is a ranked bet each time.

## The three walls I-080 found on the way to a 16,384 chunk (record these)
1. **Forward scratch is O(tokens)**: 1,761,887 B/token (993,280 of it a per-token full-vocab f32 row) => 26.92 GiB/rank, so a 16,384 chunk needs
   **36.69 GiB on a 15.38 GiB card**. Removing the vocab row still leaves 11.75 GiB before weights. **The scratch must become O(tile).**
2. **Host RAM**: the Rust prefill scratch `vec![0.0f32; chunk*vocab]` is **15.16 GiB zeroed every call**; with the 47.7 GiB PLE table that is
   **62.9 GiB against 62 GB**. It must sample only the requested rows.
3. **At context 262,144 the checkpoint does not open at all**: `load: the checkpoint does not fit: vram_below_resident_set`. The user's target
   context therefore needs **I-042's layer-sharded KV** before any long-context number is even measurable.
Bonus: `state.tokens_max` (448), not `token_bound_max` (1024), is what refuses a bigger chunk - and the refusal says "the core refused the arguments"
when it is the host refusing, which will mislead the next lane.

## Backlog, ranked (re-rank after every result)

**Prefill — 19.5 ms/token, GPU-bound, fetch-dominated (35.3 GB/chunk at 6.7 GB/s)**
- **P1. I-081 chunk budget upward** (queued next). The one lever stage 59 identified: fewer slab bytes per token, 36× at 16,384.
- **P2. Pool capacity via FP8 dense part 2** (`gemv_fp8_rows` + prefill form): ~5.4 GB of VRAM that buys pool slots, and 7 % of decode dtype.
  Measured expectation from stage 52: dtype alone is −6.5 ms/token decode; the VRAM is worth more than the dtype.
- **P3. `attn_prefill` (1.129 s/chunk, 11.6 %) on tensor cores.** Mandatory before any large-chunk claim: 12 full layers see 36× more keys per token
  at 16,384, so attention may well be the wall rather than the fetch.
- **P4. `ew_hyper_mix_bf16` (1.022 s/chunk, 10.5 %).** This family was the one-SM bug in stage 39 (grid `blockIdx.x = token`); audit it at prefill the
  way I-065 audited batch 1, and at batch 1 again.
- **P5. Grouped batch capacity.** The provider holds 10 experts, so a batch launch pads 108 useful rows to 263.5 (2.44×). Only matters once compute
  is the wall again — i.e. after P1.
- **P6. Cold-fetch path is at the link** (8.02 GB/s against 7.11 single-stream). No lever there except fewer bytes: P1 + P2.

**Decode — 93.8 ms/token, 5.85 J/token, kernels 72 % of wall, 26 % copy-engine**
- **D1. I-082 the carry-over** (queued): grouped prefill leaves the pool shifted → 4,213 → 4,620 cold/token, 93.84 → 98.35 ms.
- **D2. Pool size** (needs P2's VRAM): cold fetches 338/token at 29.6 % hit on a cold start, 131 at 72.7 % steady. The link is saturated, so bytes are
  the only lever.
- **D3. The 262k measurement nobody has run**: `INFERNO_LONG_CONTEXT=2103` (~2.8 h, never executed) and the indexer's 2,619 µs/token at 262k against a
  0.24 ms bound. This is the context the product is for; measuring it is worth a whole lane even with no fix attached.
- **D4. Dense GEMV efficiency at batch 1** (343.6 GB/s = 80.5 % of roofline — already good; leave unless a number says otherwise).

**Correctness / durability (CPU-only, cheap, run beside a GPU lane)**
- **C1. I-079b ABI generator** (running).
- **C2. Finish the typed-buffer census**: 56 raw `State` fields and 57 raw `launch*` wrappers remain; `gemv.*`, `elementwise.*`, `gdn.*`, `glue.*`,
  `moe_shared_*` can still carry a dtype the wrong way.
- **C3. `inferno_load_free_vram` asserts `target.* > 0`** — a panic across the C ABI if a card is ever completely full (tiger-style violation).
  Decision is mine to make: return a named refusal code, not an assert.
- **D5. I-041** (Zig shards abort ~1 in 3 at `c.free`) — flaky, invisible in green runs.

**Not tonight, on purpose**
- **MTP (I-058)** — the user gated it: enable only after base speed plateaus. Still true.
- **Phase X (TP=4 / EP=4)** — single GPU first, twice instructed.
- **Any quality trade** — W4A4, FP8 dense enablement, MXFP4 requant: measured and reported, never enabled.
