# GDN scan after `blocked_col`: phase ablation, and the hi/lo split packed to 6 instructions a pair (1.083×, byte-identical)

2026-12-17, slot-15, branch `lane/w4a8-4x` (code `07e2707`, this note). The shipped default is
`gdn_prefill_mma_blocked_col` (20.495 ms at the production shape, `9d89cb410d9a9f00`). This lane
re-ablated its remaining terms, then cut the largest shared component — the bf16 hi/lo operand
split — byte-identically.

## 1. Phase ablation of `gdn_prefill_mma_blocked_col` (control 20.456 ms)

`tools/bench/gdn_prefill_shape.cu` (production shape, 16,384 tokens, 16 k-heads × 128, 48 v-heads
× 128, chunk 64), 20 iterations, one binary an arm, `/tmp` copy of `gdn.cu` with one block gated by
a runtime-false `tokens < 0` so launch geometry, shared layout and instruction footprint are
unchanged. Exclusive box lock, 01:06:18–01:06:52 (load 4.58 decaying off the qualitygate's exit,
busiest card 2 MiB on acquire). Control reproduced twice around the arm list: 20.439 / 20.445 /
20.456 ms (vs the recorded 20.495, −0.3 %).

| arm (block skipped) | ms | Δ ms | share of 20.456 |
|---|---:|---:|---:|
| control (`blocked_col`) | **20.456** | — | — |
| stage D (query/key · state) | **14.964** | **−5.492** | **26.8 %** |
| intra-chunk dot matrix | 15.898 | −4.558 | 22.3 % |
| cum/beta + key staging | 17.856 | −2.600 | 12.7 % |
| state update | 17.986 | −2.470 | 12.1 % |
| intra-chunk output contraction | 18.867 | −1.589 | 7.8 % |
| blocked-solve off-block products | 19.417 | −1.039 | 5.1 % |
| column diagonal solve | 19.624 | −0.832 | 4.1 % |
| remainder (epilogues, barriers, cum scan, row_acc/out) | — | 1.88 | 9.2 % |

Sum 18.58 ms = 90.8 % of the launch; the ablated parts are not fully additive (a skipped phase
also lets its dependent loads drain) but each arm names its own block.

**Largest term: stage D, 5.49 ms = 26.8 % = 1.368× if removed outright.** The next two are the
intra-chunk dot (4.56 ms) and the staging + state update pair (~2.5 ms each). All three big terms
are `m16n8k16` contractions driven by `gdn_split_pair`, and the split is **4,640 pairs /
chunk-block = 36 % of the remaining instruction stream** (static SASS: 3,344 instructions; the
inner k-loops are 149–207 instructions each, of which 24–48 are conversion instructions).

## 2. The cut: one `cvt.rn.bf16x2.f32` per word instead of two scalar conversions + a `prmt` pack

Old (10 instructions a pair: 4 `F2F.BF16.F32`, 2 `IMAD.U32` shifts, 2 `FADD`, 2 `PRMT`):
`__float2bfloat16_rn` twice → `gdn_pack`; residual `x - __bfloat162float(h)` → two more
`__float2bfloat16_rn` → `gdn_pack`.

New (6 instructions a pair):
```
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(high) : "f"(x1), "f"(x0));  // F2FP.BF16.F32.PACK_AB
h0 = high << 16;  h1 = high & 0xffff0000;                              // shift + LOP3
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(low) : "f"(x1 - h1), "f"(x0 - h0));
```
`cvt.rn.bf16x2.f32 d, a, b` packs `a` in the high half and `b` in the low half (the CUDA header's
`__floats2bfloat162_rn` emits `cvt %0, %2, %1` for `(a, b)`), so `%1 = x1` high, `%2 = x0` low is
the old `gdn_pack(low = h0, high = h1)` word; round-to-nearest-even per element is identical.
ptxas: 96 registers, 0 stack, 0 spills (unchanged).

### 2.1 Identity and bench

- **`split_test`** (1,048,576 random finite f32 pairs across exponents + 196 edge pairs incl. ±0,
  1e-45, 1e-38, 3.39e38, 1/3): `hi_mismatch=0 lo_mismatch=0`.
- **Kernel output**: `--dump-bc` at 128 tokens, `blocked_col` old vs new binary: out (786,432
  bf16 words) identical, state (786,432 f32 words) identical. The `report_difference` line against
  the shipped FFMA reference is also identical in both binaries (out 10,441/100,663,296 words
  differ, max |d| 16.0 of max 7.744e3; state 785,687/786,432 differ, 2.648e-05 of max).
- **Bench** `/tmp/l15d/fast_*` (same binary shape, blocked_col only, 20 iterations, card 0, under
  the box lock; two repeats each):

| arm | ms (run 1 / run 2) | ratio |
|---|---:|---:|
| scalar split (`gdn_split_pair` before) | 20.439 / 20.445 | — |
| **packed split** | **18.869 / 18.881** | **1.083×** |

Breadth check: in-tree `tools/bench/gdn_prefill_shape.cu` (now times `blocked_col` too — the
shipped default arm was missing from the bench): shipped FFMA 44.151, tensor both 27.593, blocked
23.091, **blocked_col 18.925 ms** (`vs blocked −18.0 %`, `vs shipped −57.1 %`). Session-to-session
variance is visible on the `blocked`/FFMA controls (23.091 vs the recorded 24.671 = −6.4 %); the
paired same-binary `fast_base`/`fast_opt` ratio is the one to quote.

### 2.2 Rule-44 pricing (stated, not hidden)

- Scan: 20.44 → 18.875 ms = **1.083×** — **just under the ~1.1× swing bar** and 12 % fewer
  instructions did not convert 1:1 to time: the scan is partly latency/barrier/expf bound (a 19 %
  static instruction cut bought 8.3 %). The ablation also puts the biggest term at stage D (5.49
  ms), and the split is a component spread across stage D / dot / state / intra-out.
- Wall: scan 737.8 → 681.2 Σ4 (−56.6 Σ4); rank 1 (max, ~9–10 GDN layers) saves ~18 ms compute →
  **~−18 ms wall ≈ 11 % of the 162 ms gap**, ≈1:1 while rank 1 stays the max.
- It is byte-identical and zero-risk (digest + gate below), but as a standalone item it is a
  **0.9× swing on the rule-44 gate** — it only pays as a step toward the stage-D swing.

## 3. Gates, digest, commit

- Digest (`INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release
  --test real_determinism`): **ROW-DIGEST `9d89cb410d9a9f00` twice**, 0 of 248,320 logits differ,
  189.62 s — the shipped default digest, as a byte-identical change must.
- `tools/lane-gate.sh` under `tools/gpu-lock.sh`: **passed (fast)** (01:07:11 → 01:13:24).
- Code commit `07e2707`: `core/src/kernels/gdn.cu` (the split) +
  `tools/bench/gdn_prefill_shape.cu` (`blocked_col` arm added: launch, occupancy attribute,
  `report_difference`, timing print).

## 4. What remains (the next swing is stage D, not more split micro-cuts)

- **Stage D 5.49 ms** is now the largest term, and its warp layout duplicates the state B split 8×
  (4 row bands × 2 products) and the state loads 8×. One warp handling **both products** for the
  same 16-row band × 32 columns shares the B fragments and splits (16 pairs / 24 mma per warp-k
  instead of 2 × 12 / 12, 8 warps active instead of 16): static estimate −7.5k of ~77k
  warp-instructions a chunk-block ≈ **1.06× on the scan**, byte-identical (each output element's
  mma accumulation order over k is unchanged). Cost: 32 accumulator registers instead of 16
  (96 → ~112–127 regs; 128 is the 512-thread ceiling) — ptxas check first.
- **Arithmetic swing (not run, needs parent sign-off)**: drop the `lo` word and the two cross
  passes — 1 `F2FP` + 1 `m16n8k16` per operand pair instead of 6 instructions + 3 mma, static
  estimate ~1.5–1.7× on the scan, but precision is bf16's 2^-9 instead of 2^-18; KLD unknown and
  unmeasured (4-chunk probe then 100 chunks at T=512 vs control 0.05430).
- The staging loop's runtime division (138 instructions per 4-element iteration) was rewritten
  incrementally and compiled to a non-unrolled 31-instruction loop + a division prologue — flat on
  static count, **not benched**; a float4 staging path (`k_head % 4 == 0`) is the version worth
  trying (≈3 instructions per element vs 34.5).
- **The T=66 gate on the shipped default (blocked_col + depth-2 hop) read 0.05567 against the
  0.05568 bar — 0.00001 inside** (`/tmp/kld-q4/t66_d2.log`, 100 chunks, 00:59); the parent's call.

## Provenance

| arm | command |
|---|---|
| split identity | `/tmp/l15d/t/split_test` (1,048,576 pairs, old vs new `gdn_split_pair`) |
| ablation builds | `/tmp/l15d/gdn_abl_{staged,dot,state,stage,offblock,colsolve,intraout}.cu` from `gdn_base.cu`, binary `/tmp/l15d/fast_abl_*` (`bench_fast.cu`) |
| bench | `/tmp/l15d/fast_{base,opt} 20` under `tools/gpu-lock.sh /tmp/l15d/run_measure.sh`, 01:06:18–01:06:52 |
| in-tree bench | `/tmp/l15d/gdn_bench_intree 20` (built from `tools/bench/gdn_prefill_shape.cu` + the cut), log `/tmp/l15d/bench_intree.log` |
| word identity | `/tmp/l15d/d128_{base,opt}.bin` via `--dump-bc --tokens 128`; `cmp` identical |
| digest | `/tmp/l15d/digest.log` — `9d89cb410d9a9f00` ×2 |
| gate | `/tmp/l15d/gate.log` — lane-gate passed (fast) |
| logs | `/tmp/l15d/measure.log` (ablation + bench + identity), `/tmp/l15d/bench_intree.log` |
