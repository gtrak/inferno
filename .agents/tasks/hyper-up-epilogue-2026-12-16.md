# hyper read (the last fusible read): ldmatrix fragments + L2-prefetched `up` epilogue — in-tree bench 1.362 -> 1.255 ms = 1.085x (arm 1.165x), byte-identical

2026-12-16 21:40, worktree `slot-18` at `d4d0084` + code commit `d3cc740`. Shipped kernel
`ew_hyper_mma_single_fused_bf16` (the default fused-read one-term block: scale pass folded
into the `down` staging loop, bench 1.362 ms, digest `0fbd2d6b82aea526`, KLD T=512 0.05425).
Bench `tools/bench/hyper_single_phases.cu` at the walk-2,048 shape (64 blocks, 2 blk/SM).

## 1. The read cannot be fused; it can be made to cost less

The fused block reads the 84 MB f32 activation twice: the `down` staging (needed by the MMA)
and the `up` epilogue (`(raw * scale) * gain`, 32 tokens x 4 streams x 64 columns a window —
84 MB per launch against a 32 MB L2, so every window line is a DRAM miss). The epilogue can
neither reuse the staged values nor merge with a neighbour phase:

- the block's activation working set is 32 tokens x 10,240 columns x 4 B = **1.31 MB**, 26x
  the 49,700 B shared request (49,664 B used, 2 blocks/SM by rule 37); even a bf16 copy is
  655 KB;
- the epilogue's `sigmoid(acc_s(token, column))` is a function of the **completed** `down`
  reduction (`mixv` over all 10,240 columns), so no order of the two phases puts the staged
  slice (`a`, one 32-column chunk, overwritten each kc) and the epilogue on the same column
  window at the same time; a global scratch would write 655 KB + read 655 KB to save an
  84 MB read of the same bytes;
- smaller token tiles do not fit either (1 token/block: 41 KB of raw inside shared, but the
  13.1 MB of mix weights are then re-read per token — 26.8 GB of L2 traffic a launch).

So the arm attacks the **cost** of the re-read, byte-identically:

1. **`ldmatrix.x4/x2` for both k loops' A and B fragments** — one shared-memory instruction a
   warp in place of four `LDS.32` (`hm_pair`/`hm_a_words`): the up k chunk goes 32 -> 8
   fragment instructions, the down chunk 28 -> 10. Requires each row 16 B aligned: the
   conflict-free `hs_pad` strides are (80 B and 656 B), and `hs_block_fused` drops the unused
   `ew_scratch` gap (36 B) so `a` and `mixv` start at 26,112 B and 28,672 B instead of 4 mod
   16 — 49,664 B total, inside the launcher's 49,700 B request.
2. **L2 prefetch of the epilogue's lines at the top of each window** — one 128 B line a
   thread, 256 threads = 32 tokens x 4 streams x 2 lines covers the block's whole window
   read, issued before the k loop so its MMA work (~1,000+ cycles) covers the fill.
   `prefetch.global.L2` is a hint; no value moves.

**Assertions in the fragment helpers cost the block its registers.** The first in-tree build
with `assert(matrix != nullptr)` / `assert(stride % 8 == 0)` in `hs_ldm_*` (a branch to
`__assertfail` inside the k loop) read **104 B stack / 192 B spill stores** and measured
**1.490 ms** in-tree — slower than the shipped 1.36 ms. Removing them (the `hm_pair` rule)
gives 24 B stack / 36 B stores — the shipped block's own 36 B / 20 B, 128 regs.

## 2. Bench (screening tier: card 3, `tools/gpu-lock.sh --card 3`, 21:33)

`/tmp/sl18/hp_arms4` — 13 arms in one binary, each byte-compared against the shipped
`ew_hyper_mma_single_fused_bf16` (`/tmp/sl18/arms4_card3.log`; 12 warm-up + 6 x 50 launches):

| arm | ms | vs control | values |
|---|---:|---:|---|
| **control `ew_hyper_mma_single_fused_bf16`** (pre-edit) | **1.350 / 1.355** | — | — |
| copy control (same block, no fallback) | 1.404 | 0.965x | 0 differ |
| **ldm + L2 prefetch** | **1.159** | **1.165x** | **0 of 5,242,880 mixed, 0 of 8,192 inject differ** |
| ldm alone | 1.215 | 1.111x | 0 differ |
| L2 prefetch alone | 1.398 | ~1.00x (vs 1.404 copy) | 0 differ |
| ldm + L2 prefetch + hoisted activation base (`lean`) | 1.172 | 1.152x | 0 differ |
| ldm + dual-m epilogue loads | 1.297 | 1.041x | 0 differ |
| dual-m epilogue loads alone (`epi2`) | 1.449 | 0.932x | 0 differ |
| descending window order (`desc`) | 1.401 | 0.964x | 0 differ |
| fast sigmoid (`__expf`/`__fdividef`) | 1.294 | 1.043x | worst 1.79e-7 (arithmetic) |
| ldm + desc + fast + prefetch | 1.103 | 1.224x | worst 1.79e-7 (arithmetic) |

Byte-identity is the MMA operands: `ldmatrix` returns the same 32-bit fragment words
`hm_pair`/`hm_a_words` produced, and the prefetch is a hint. The engine gate is the digest
pair, not KLD.

### 2b. The committed kernel, in-tree (card 2 screening, 21:39, 50 iters)

`tools/bench/hyper_single_phases.cu` against the edited tree (`/tmp/sl18/hp_tree2`,
`/tmp/sl18/tree2_card2.log`):

| arm | ms | vs pre-edit 1.362 |
|---|---:|---:|
| pre-fusion four-pass reference | 1.606 | — |
| `ew_hyper_mma_single_layout_bf16` (`INFERNO_HYPER_READ_FUSED=0`) | 1.561 | — |
| **`ew_hyper_mma_single_fused_bf16` (this tree)** | **1.255** | **1.085x** |
| `ew_hyper_mma_single_fused_pf_bf16` (`=pf`, byte-identical to plain) | 1.451 | — |

Values: the in-tree kernel differs from the pre-fusion four-pass reference by the same
5,240,493 `mixed` values / 0.000118 worst and 6,138 `injection` values as the shipped fused
kernel did (pre-edit log `/tmp/l15/hp_arms.log`), and `=pf` vs plain is 0 differ. The gap to
the 1.165x arm is the production entry's 5 loop-carried spills (24 B stack / 36 B stores vs
the 9-arg bench kernel's 0); dropping the runtime-shape fallback gives 16 B / 24 B spills.

## 3. What was not taken

- **Fast sigmoid** (`1.294`, worst |d| 1.79e-7): an arithmetic change and only 1.043x alone;
  the combined `ldm+desc+fast+prefetch` 1.103 ms is the arithmetic arm, not taken without a
  KLD margin decision (the epilogue's sigmoid is already gated by the blocked-solve default at
  T=66 0.05504 vs the 0.05568 bar).
- **Dual-m epilogue load batching** (`epi2`, 1.449 ms): worse — it doubles the live raw
  registers at the epilogue and ptxas spills; dropped.
- **Hoisted activation-fetch bases (`lean`)**: 1.328 alone vs 1.350, but spills 8/72 B under
  ldm and adds nothing over `ldm + prefetch` (1.172 vs 1.159); dropped.
- **The two-term block (`ew_hyper_mma_bf16`, layers 0-5), priced, not built (rule 44):**
  96 launches a chunk, all on rank 0 (2.535 ms each = 243.4 ms of rank 0's compute; the
  accounting note's table). Rank 1 is the max rank (2,672.6 vs 2,584.4 ms at the 3,813.750 ms
  wall), so a cut on rank 0 pays only 1/N = 1/8: a 1.144x fusion there would move the wall
  **-3.8 ms** (243.4 x 0.126 / 8), and even an infinite speedup caps at -30.4 ms. Below the
  ~50 ms / 10 %-of-gap bar. Excluded by price, not quality.

## 4. Owed before this is quotable

1. **In-tree bench re-run** — DONE on the screening tier (card 2, 1.255 ms, §2b). A
   whole-box confirmation is still owed for a quotable number.
2. **Engine digest pair**: `INFERNO_DET_RUNS=2 cargo test --release --test real_determinism`
   at 16,384 — expected unchanged **`0fbd2d6b82aea526`** (byte-identical in the bench; the
   shared layout shift is a base rotation and the prefetch is a hint).
3. **`zig build test-attn-ew`** (elementwise/hyper kernel shard).
4. **Wall arm**: rank 1 (max) runs 208 one-term launches a chunk at 1.362 ms = 283 ms of its
   2,672.6 ms compute; 1.165x on the kernel cuts it 40 ms -> wall ≈ **-40 ms** (3,813.750 ->
   ~3,774 ms, 4,296 -> ~4,341 t/s), predicted from the kernel ratio before measuring.

## Provenance

| item | path |
|---|---|
| arm bench (13 arms, byte-compare vs control) | `/tmp/sl18/hp_arms4`, log `/tmp/sl18/arms4_card3.log` |
| bench source | `/tmp/sl18/tools/bench/bench_arms.cu` |
| first in-tree build (assert spill regression: 104/192 B, 1.490 ms) | `/tmp/sl18/build_tree.log`, `/tmp/sl18/tree_card3.log` |
| committed build (36/20 spills) | `/tmp/sl18/build_final.log` |
| in-tree bench (ready, not yet run under lock) | `/tmp/sl18/hp_tree2`, source `tools/bench/hyper_single_phases.cu` |
