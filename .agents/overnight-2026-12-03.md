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
1. **I-081 — raise the derived chunk budget and measure UPWARD** (GPU). `prefill_logits_at` refuses any chunk above `limits.chunk_tokens`, and the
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
