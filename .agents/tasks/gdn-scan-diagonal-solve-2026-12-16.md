# GDN scan: the diagonal-solve term is 5.07 ms (1.259× the blocked scan) — one thread a column cuts it 1.204×

2026-12-16, slot-15. The term was priced by direct ablation of `gdn_prefill_mma_blocked`
(§1: 5.07 ms = 20.6 % of the launch). The brief's 8-row second level was built and benched
(§2): **25.458 vs 24.639 ms = +3.3 % slower**, reverted, no KLD arm. The committed arm is the
**one-thread-per-column diagonal solve** (§3), behind `INFERNO_GDN_MMA=blocked_col`, **default
off**: bench **24.671 → 20.495 ms = 1.204×** on the scan (2.18× the FFMA shipped form), KLD
T=512 100 chunks **0.05425 → 0.05430 (+0.00005)**, gate passed, arm digest
**`9d89cb410d9a9f00`**. The default stays `blocked`; the default path is untouched and its
digest remains **`0fbd2d6b82aea526`** (§3.4).

## 1. The diagonal solve is 5.07 ms of the 24.65 ms blocked launch (1.259× if removed)

`tools/bench/gdn_prefill_shape.cu`, production shape (16,384 tokens, 16 k-heads × 128,
48 v-heads × 128, chunk 64), 20 iterations, one binary per arm, exclusive lock, box idle
(21:20:35, load 2.10 → 1.80, busiest card 2 MiB on acquire). The ablation skips the four 16-row
serial diagonal loops in the `kBlockedSolve` branch (`for (int step = 0; step < (tokens < 0 ? mma_m : 0); ++step)`),
so launch geometry, shared layout and the instruction footprint of every other phase are unchanged.

| arm | `gdn_prefill` (FFMA) | `gdn_prefill_mma` (tensor both) | **`gdn_prefill_mma_blocked`** |
|---|---:|---:|---:|
| control (current tree, recorded) | 44.549 (44.423) | 29.903 (29.811) | **24.651 (24.552)** |
| diagonal solve loop skipped | 44.679 | 30.025 | **19.580** |
| Δ | | | **−5.071 ms** |

**The diagonal-solve term is 5.071 ms = 20.6 % of the blocked launch = 1.259× on the scan.**
The control reproduced the recorded numbers in the same session (+0.3–0.4 %: FFMA +0.28 %,
tensor both +0.31 %, blocked +0.40 %), and the blocked arm was re-timed in a second binary in the
same session at 24.639 ms, so the delta is not a cross-build artefact.

This is the residual after the blocked solve (`c961485`): the shipped tensor arm's whole solve
loop ablated to 13.91 ms (`98956d7`), the blocked arm took 5.26 ms of it, and what is left in
this term is the four diagonal 16×16 serial solves — 64 serial row-steps a chunk, each with 1–2
lane iterations, an 8-lane `gdn_sum_lanes` butterfly (3 `shfl`), a shared store and `__syncwarp`.

## 2. The 8-row second level (`blocked8`) is 3.3 % slower, not faster

Built as briefed: the substitution in **eight 8-row blocks** instead of four 16-row ones
(off-block product `U[row_base..+8][0..row_base) · v_<row_base` as an `m16n8k16` on the low 8 M
rows, high 8 k values masked on an odd block's last tile; the diagonal 8×8 stays serial with at
most 1 inner iteration a lane). It was a temporary kernel entry (`gdn_prefill_mma_blocked8`,
then reverted; the committed third template parameter is the column solve of §3, not this).
Same bench, second binary (`gdn_shape_repo8`), same session:

| arm | ms | vs blocked |
|---|---:|---:|
| `gdn_prefill_mma_blocked` (control in the same binary) | **24.639** | — |
| `gdn_prefill_mma_blocked8` | **25.458** | **+3.3 % (0.968×)** |

Numerics, `--tokens 128` (the length where the synthetic signal is finite; at 16,384 both arms
reach `inf` and nothing may be read off it):

| arm | state max abs diff (rel. max 3.466e3) | out words differing of 100,663,296 | non-finite |
|---|---:|---:|---:|
| `gdn_prefill_mma_blocked` | 2.620e-05 | 10,436 | 0 |
| `gdn_prefill_mma_blocked8` | 2.676e-05 | 11,111 | 0 |

Max `|d|` of the output is 16.0 on max `|out|` 7,744 = one bf16 ulp; chunk 0 moves 3,993 words
against blocked's 3,735. So it is the expected rounding-level reassociation — and it is slower.

**Why it loses (rule 25: the implementation, not the idea of blocking).** Eight blocks of eight
still carry the same **64 serial row-steps** (the dependent chain load → multiply-subtract →
3 `shfl` → store → `__syncwarp` is per row and unchanged); the only work removed is the second
inner-loop iteration on the 28 rows per chunk that had one (88 → 56 warp loop iterations), while
the off-block tensor work rises from 6 to 16 `m16n8k16` k-steps (each uses an M=16 tile for 8
rows, and odd blocks mask half a k-tile) and the block barriers rise from 8 to 16 per chunk. The
added off-block + barrier cost (≈0.8 ms) exceeds the removed inner-iteration saving. The same 64
row-steps are why an 8-row *blocking* cannot reach the 1.259× term: the chain, not the inner
loop, is what costs the 5.07 ms.

## 3. The committed arm: one thread per value column (`INFERNO_GDN_MMA=blocked_col`)

`gdn_prefill_mma_body<kTensorDot, kBlockedSolve, kColumnSolve>`; the new entry
`gdn_prefill_mma_blocked_col` instantiates `<true, true, true>`. Only the diagonal 16×16 solve
changes: threads `0..v_cols-1` (64 threads = 2 warps) each own one value column, read their
block's 16 staged right-hand sides once into registers (`float solved[16]`), run the forward
substitution in place against the earlier solved registers, and write the 16 results back once.
`row_out[row][inner]` is the same address across the warp (a broadcast shared read) and the only
shared traffic inside the solve. No `shfl` reduction, no per-row shared write/read, no
`__syncwarp`; the per-step chain is a multiply-subtract sequence against registers. The off-block
`m16n8k16` products, block geometry (four 16-row blocks), shared layout (100,608 B), launch
geometry and the intra-chunk output / state update are unchanged. ptxas: **96 registers, 0 bytes
stack frame, 0 spill stores, 0 spill loads** (identical to `blocked`).

### 3.1 Bench — 24.671 → 20.495 ms = 1.204× on the scan

`gdn_prefill_shape.cu` (slot-15 tree's `gdn.cu`), production shape, 20 iterations, one binary
with both arms, exclusive lock, 21:36:12 session (load 2.08 2.59 2.72 on start, busiest card
2 MiB on acquire):

| arm | ms | us/token | vs blocked |
|---|---:|---:|---:|
| `gdn_prefill` (FFMA shipped) | 44.600 | 2.72 | — |
| `gdn_prefill_mma` (tensor both) | 29.980 | 1.83 | — |
| **`gdn_prefill_mma_blocked` (default control)** | **24.671** | **1.51** | — |
| **`gdn_prefill_mma_blocked_col`** | **20.495** | **1.25** | **−16.9 % = 1.204×** |

`blocked_col` is 2.18× the FFMA shipped form (−54.0 %); the control reproduced 24.552 → 24.671
(+0.5 %).

### 3.2 Numerics at 128 tokens (same binary)

| arm | state max abs diff (rel. max 3.466e3) | out words differing of 100,663,296 | chunk 0 | non-finite |
|---|---:|---:|---:|---:|
| `gdn_prefill_mma_blocked` | 2.620e-05 | 10,436 | 3,735 | 0 |
| `gdn_prefill_mma_blocked_col` | 2.648e-05 | 10,441 | 3,722 | 0 |

Max `|d|` of the output is 16.0 on max `|out|` 7,744 (one bf16 ulp); state max `|d|` 9.180e-02
(2.648e-05 of max). Same rounding class as `blocked`. At 16,384 both reach `inf` (as recorded).

### 3.3 KLD — T=512, `qualitygate` (`INFERNO_SHARD_LOAD=1`), fresh control in the same run

| chunks | arm | KLD mean | median | p99 | max | top-1 | mean \|dlogp\| | ln(PPL/base) | PPL |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | control (`blocked`) | 0.07327 | 0.00401 | 0.9460 | 1.7475 | 94.12 % | 0.11376 | −0.00188 | 2.0335 |
| 4 | `blocked_col` | 0.08048 | 0.00468 | 1.1162 | 2.5207 | 94.02 % | 0.12405 | 0.01325 | 2.0645 |
| 100 | control (`blocked`) | **0.05425** | 0.01195 | 0.6310 | 7.9618 | 92.27 % | 0.11113 | 0.00335 | 3.2843 |
| 100 | **`blocked_col`** | **0.05430** | **0.01185** | 0.6383 | **4.9417** | **92.34 %** | **0.11094** | 0.00586 | 3.2925 |

**The 100-chunk delta is +0.00005 — essentially neutral** (median, max, top-1 and mean |dlogp|
slightly better, p99 and ln(PPL/base) slightly worse; arm reads 0.05430, 0.00138 inside the
0.05568 bar at T=512). The 4-chunk probe is noisy and reads +0.00721 worse — the same probe moved
by −0.00445 between tensor and blocked solves whose 100-chunk delta was −0.00054, so it is not a
gate. The T=66 gate on this arm is the parent's after a wall arm (current default's T=66 is
0.05504, 0.00064 inside the 0.05568 bar; the T=512 → T=66 offset is config-dependent). Timings
of the 100-chunk arms: control 811 s, `blocked_col` 792 s.

### 3.4 Gates and digests

- `tools/lane-gate.sh` (slot-15, under the lock, 22:07:36 → 22:10:41): **passed (fast)** —
  zig fmt, core build ReleaseSafe, device-free shard (50.6 s), quad-rank group, cargo fmt,
  cargo clippy `-D warnings`, cargo build --release.
- **Shipped default path untouched** (`INFERNO_GDN_MMA` unset → `blocked`):
  `INFERNO_SHARD_LOAD=1 INFERNO_DET_RUNS=2 INFERNO_DET_CONTEXT=16384 cargo test --release
  --test real_determinism`: **ROW-DIGEST `0fbd2d6b82aea526`** twice, 0 of 248,320 logits differ,
  0 difference, 187.21 s — the new entry point changes nothing on the default path.
- **Arm digest** (`INFERNO_GDN_MMA=blocked_col`, same command): **ROW-DIGEST `9d89cb410d9a9f00`**
  twice, 0 of 248,320 logits differ, 191.17 s. This is the value the default flip will carry.

The default stays `blocked`; flipping it to `blocked_col` is the parent's after a wall arm.

## 4. What remains

The one-thread-per-column solve cuts the 5.07 ms term by 4.18 ms (24.671 → 20.495). The residual
0.89 ms includes the four `__syncthreads()` barriers around the blocks and the off-block tensor
products, not the diagonal chain. The scan is now 36 × 20.495 = 737.8 Σ4 (was 883.8 Σ4) → the GDN
family 2,941.8 → 2,795.8 Σ4 (1.76 → 1.67× basalt's 417/stage). A wall arm and the T=66 KLD gate
are owed by the parent; rank 1 carries ~9 GDN layers so the scan cut alone is ~38 ms of its
compute (paying ≈1:1 on the 3,813.75 ms wall while rank 1 stays the max rank).

## Provenance

| arm | command |
|---|---|
| ablation | `gpu-lock.sh` -> `/tmp/l15b/gdn_shape_base 20` (control) and `/tmp/l15b/gdn_shape_abldiag 20` (`/tmp/l15b/gdn_abl_diag.cu`: only the blocked diagonal loop bound changes to `(tokens < 0 ? mma_m : 0)`), 21:20:35–21:21:02 |
| blocked8 (refuted) | `/tmp/l15b/gdn_shape_repo8 20` (binary includes the slot-15 tree's `gdn.cu` with `gdn_prefill_mma_blocked8`), same session; numerics `--tokens 128` |
| blocked_col bench | `/tmp/l15c/gdn_shape_col 20` (slot-15 tree `gdn.cu`, `blocked` and `blocked_col` in one binary), under `gpu-lock.sh /tmp/l15c/run_col.sh`, 21:36:12 |
| blocked_col numerics | same binary, `1 --tokens 128` |
| KLD | `/tmp/l15c/kld-{probe-,}control-{4,100}.log`, `/tmp/l15c/kld-{probe-,}blocked_col-{4,100}.log`, summary `/tmp/l15c/kld_summary.txt` |
| gate | `/tmp/l15c/gate.log` |
| default digest | `/tmp/l15c/digest.log` — `0fbd2d6b82aea526` ×2 |
| arm digest | `/tmp/l15c/col_digest.log` — `9d89cb410d9a9f00` ×2 (`INFERNO_GDN_MMA=blocked_col`) |
| control reproduction | FFMA 44.549 (44.423), tensor state 36.531 (36.553), tensor both 29.903 (29.811), blocked 24.651 / 24.639 / 24.671 (24.552) |
| logs | `/tmp/l15b/bench_queue.log`, `bench_base.log`, `bench_abldiag.log`, `bench_repo8.log`, `bench_repo8_num.log` |
