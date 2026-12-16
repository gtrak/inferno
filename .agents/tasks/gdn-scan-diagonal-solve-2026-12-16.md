# GDN scan: the diagonal-solve term is 5.07 ms (1.259× the blocked scan) — the 8-row second level loses (+3.3 %)

2026-12-16, slot-15. **No engine change committed.** The term was priced by direct ablation of
`gdn_prefill_mma_blocked` (§1, 5.07 ms = 20.6 % of the launch), the 8-row second level was built
behind `INFERNO_GDN_MMA=blocked8` and benched (§2): it is **25.458 vs 24.639 ms = +3.3 % slower**,
so it was reverted and no KLD arm was run on it. The default stays `blocked`; the shipped tree
source is unchanged from `d4d0084`, so the shipped digest stays `0fbd2d6b82aea526`.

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

Built as instructed: the substitution in **eight 8-row blocks** instead of four 16-row ones
(`gdn_prefill_mma_body<true, true, true>`; off-block product `U[row_base..+8][0..row_base) ·
v_<row_base` as an `m16n8k16` on the low 8 M rows, high 8 k values masked on an odd block's last
tile; the diagonal 8×8 stays serial with at most 1 inner iteration a lane). Same bench, second
binary (`gdn_shape_repo8`), same session:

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

## 3. What remains

The term is real (5.07 ms = 1.259× on the scan; rank 1 carries ~9 GDN layers → ~45 ms of its
compute if the whole term went away), and the next arm attacks the **per-row chain** instead of
the block size: **one thread per value column** for the diagonal 16×16 solve (64 threads = 2
warps, 16 solved rows in registers) — no `shfl` reduction, no per-row shared round-trip, no
`__syncwarp`, ~10× fewer warp instructions. That is another reassociation (the 8-lane tree sum
becomes an ascending per-thread sum), so a KLD arm if it benches ≥1.1×. Not built here.

## Provenance

| arm | command |
|---|---|
| ablation | `gpu-lock.sh` -> `/tmp/l15b/gdn_shape_base 20` (control) and `/tmp/l15b/gdn_shape_abldiag 20` (`/tmp/l15b/gdn_abl_diag.cu`: only the blocked diagonal loop bound changes to `(tokens < 0 ? mma_m : 0)`), 21:20:35–21:21:02 |
| blocked8 | `/tmp/l15b/gdn_shape_repo8 20` (binary includes the slot-15 tree's `gdn.cu` with `gdn_prefill_mma_blocked8`), same session; numerics `--tokens 128` |
| control reproduction | FFMA 44.549 (44.423), tensor state 36.531 (36.553), tensor both 29.903 (29.811), blocked 24.651 / 24.639 (24.552) |
| logs | `/tmp/l15b/bench_queue.log`, `bench_base.log`, `bench_abldiag.log`, `bench_repo8.log`, `bench_repo8_num.log` |
