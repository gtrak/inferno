# W8-ROW2 — the verify row's dense re-reads: GDN prologue + state, shared expert, router, head band, and the band-shared GDN projections and qsplit

Lane W8-ROW2 (slot-15), 2026-12-18, base `9a18239` (W7-ROW merged: marginal verify row
device 10.9 -> 2.5-2.8 ms, wall 12.7 -> ~8.0 ms; decode 19.935 ms/token). **No default is
flipped**: every new branch requires `decodeForm(tokens)` with `tokens > 1`, impossible when
`mtp_rows_max == 1` (`INFERNO_MTP_K` unset). k = 0 is byte-identical re-measured on the final
tree (§4).

---

## 0. Verdict, in one paragraph

The wall's marginal verify row went **8.41 -> 5.45 ms/row** (linear over the four gate arms;
the verify walls 2..5 rows are **28.89/36.91/43.16/54.12 -> 27.10/33.06/38.09/43.45 ms**), and
rank 0's device time for a four-row verify **14.11 -> 11.32 ms** with launches **627 -> 424**.
The four items the brief named are done and are now ~free per row (head 0.02, gdn's small
launches 0.01, router 0.07, shared 0.08 ms/row on rank 0 — §2). **The `<= ~4 ms/row` target was
not met, and the four items could not meet it**: the *measured* GDN decode launches were cheap
in device time (the state tile is L2-resident between launches), so the remaining dense term
was never the launch count but the **weight re-read** — the same mechanism as the head band —
and that is where the supervisor's extension went: the GDN projections' q8 weights (`in_proj_qkv`,
`in_proj_z`, `out_proj`) and the `q_proj` now read their weights once for the verify's rows
(§2, commits `7d74a9a`, `2bd2a7c`), plus a five-row hyper tile so a k = 4 verify stops reading
each mix matrix twice (`8e30cd2`). What is left is dominated by the **routed experts' 0.93 GB
of extra slabs at one card's 427 GB/s — 2.2 ms/row of 5.45** — and by three terms that are not
rows-form problems at all (hyper's occupancy, the recurrent state's per-row sequential compute,
the routed family's own launch cost); §5 prices them.

---

## 1. What was built

| commit | what |
|---|---|
| `ec7939d` | **GDN: the prologue and the recurrent step in one rows launch each.** `model_gdn_decode_prologue_rows` is `model_gdn_decode_prologue`'s grid and row classes with the rows looped inside each block (the conv's history ring is sequential in the token; the gate rows read at the accumulator's `hidden` stride) — one launch a layer where the rows path issued five (two `moe_convert_f32_rows` widens, `gdn_conv`, `model_gdn_prepare`, `model_gdn_decay`). `gdn_decode_reg_state_rows` is the recurrent rule and its gated norm over every row in one launch, one block a value head, the head's `k_head x v_head` state held in the column thread's registers across the loop (loaded once, stored once). `tokens == 1` keeps the one-token kernels. |
| `a80c0bd` | **shared expert, router, head band.** `gemv_q8_pair_f32x_rows` (`blockIdx.y` the half, `blockIdx.z` the row) + `denseF32RowPairRows`: one launch for the gate/up pair where `denseF32RowPair` had a one-token arm. `moe_dense_f32_gemm_row_rows`: the 2.62 MB router weight staged once for up to five activation rows (`staged_rows_max`), one accumulator a column a row. `gemv_q8_rows_shared_f32`: the token-tiled head form with an accumulator a row (`gemv_shared_tokens_max` = 5) instead of a fixed 16-slot tile, so the band is read once and the arithmetic is the rows the caller has; the tiled threshold (`band > 2`) goes away for the decode form. `denseF32RowRows` now takes the row-batched families' own batch (one launch, not one a row). |
| `7d74a9a` | **GDN projections: the band shared across rows.** `gemv_q8_rows_shared_block<Out, X, rounded>` factors the head form for both outputs and both activation dtypes; `gemv_q8_rows_shared` is the BF16-activation entry and `projectBf16Activations`' `.q8` arm takes it for `decodeForm(tokens)` 2..5 — `in_proj_qkv`, `in_proj_z`, `out_proj`, 154 MB of q8 weights a layer that `gemv_q8_rows` read once per row. |
| `2bd2a7c` | **qsplit: the band shared across rows.** `gemv_q8_qsplit_f32x_shared` (`gemv_q8_qsplit_f32x`'s parity rule and two destinations, `gemv_q8_shared_accum` underneath); `projectQHeads`' decode-form arm takes it. The shared block is now one spelling for three entries (`gemv_q8_shared_accum<X>`, `gemv_q8_shared_store<Out, rounded>`). |
| `8e30cd2` | **hyper: a five-row tile.** `ew_hyper_down_bf16_rows` / `ew_hyper_up_bf16_rows` dispatched `rows <= 2` to the two-row tile and everything else to the four-row one, so a **five-row** verify (k = 4) ran two passes and read each 6.55 MB mix matrix twice — the wall's 4 -> 5 step was 7.4 ms against 4.9 for 3 -> 4. `ew_hyper_rows_tile_max` = 5 is that tile. |

### Bit-identity, per kernel and per row (the gate the brief asks for)

* `gemv.zig` `the row-batched paired int8 gemv is bit-identical to one launch a row`: 0 of
  8224 / 20560 / 4848 bytes at 2 / 5 / 3 rows (`gemv_q8_pair_f32x_rows` against
  `gemv_q8_pair_f32x` a row, interleaved `[gate | up]` layout).
* `gemv.zig` `the shared-band head gemv is bit-identical to one launch a row`: 0 of 1024 /
  1536 / 2048 / 2560 / 600 words at 2 / 3 / 4 / 5 / 3 rows.
* `gemv.zig` `the shared-band bf16 rows gemv is bit-identical to one launch per row`: 0 of
  3072 / 6144 / 7680 / 600 words at 2 / 4 / 5 / 3 rows.
* `gemv.zig` `the shared-band qsplit gemv is bit-identical to the row-batched launch`: 0 of
  12288 / 24576 / 30720 (query and gate) at 2 / 4 / 5 rows and 216 at 3 rows.
* `moe.zig` `the row-batched one-row GEMM is bit-identical to one launch a row`: 0 of
  512 words x 2 / 4 / 5 rows, 160 x 3, and 2560 x 2.
* `gdn.zig` `the row-batched decode is bit-identical to one launch a row`: **0 of 30720
  output bits and 0 of 786432 state bits** at 2 / 3 / 5 rows at 16x48x128x128.
* `glue.zig` `the row-batched decode prologue is bit-identical to one launch a row`: 0 of
  122880 conv-history bytes, 81920 conv-output, 32768 query, 32768 key, 98304 value, 768 beta,
  768 decay at 4 rows.
* `elementwise.zig` `the row-batched hyper mix is bit-identical to the one-token split, row
  for row`: rows 2, 3 and **5** (row 5 is the new tile).
* `host/tests/mtp_verify.rs`, **guard bands on (default) and digests on**, k = 3, 16 control
  ids: ids and state digests equal at every position on all four ranks, both arms, 9 rounds,
  `rc = 0` — run after each of the five commits.
* `real_determinism` at k = 0, final tree: `ROW-DIGEST 0fbd2d6b82aea526` x2, device top-1 279.
* `perfbench --scenario decode ... --steps 64`, `INFERNO_DECODE_IDS=1`, final tree: the
  recorded chain `279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,198,248045,846,...`,
  19.839-19.866 ms/token (main 19.935).
* `zig build test-gemm-gemv`, `test-moe`, `test-attn-ew`, `test-gpu-support`, and
  `tools/lane-gate.sh` fast (fmt, ReleaseSafe build, device-free shard, quad-rank group,
  cargo fmt/clippy/release): green on the final tree.

---

## 2. The layer-cost table, before / after

Instrument: `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=10`, recorded
forward = #11 (the first teacher-forced verify), `INFERNO_GUARD_BANDS=0
INFERNO_MTP_VERIFY_DIGEST=0`. **Read the family device ms, never the `wall_ms`** (the cost
printing is inside it). Load 1.6-2.9 on the before run and 1.7-3.7 on the after runs.

### Rank 0, four rows (k = 3): `before-audit-k3.log` vs `audit-c-k3.log`

| family | before ms [launches] | after ms [launches] | marginal row after | what moved |
|---|---:|---:|---:|---|
| inputs (head band + argmax) | 1.09 [13] | **0.48 [13]** | 0.02 | `gemv_q8_rows_tiled_f32` 1.031 -> `gemv_q8_rows_shared_f32` 0.410 |
| ple | 0.21 [7] | 0.22 [7] | -0.06 | untouched |
| hyper_read | 1.99 [84] | 2.03 [84] | 0.24 | untouched at 4 rows (see §5) |
| gdn | 4.02 [143] | **2.64 [66]** | 0.15 | `gemv_q8_rows` 3.216 -> `gemv_q8_rows_shared` 2.026; the five prologue launches -> `model_gdn_decode_prologue_rows` 0.063 [11]; `gdn_decode_reg_state` 0.496 [44] -> `gdn_decode_reg_state_rows` 0.446 [11] |
| qsa_projections | 1.06 [24] | **0.92 [24]** | 0.19 | `gemv_q8_qsplit_f32x_rows` 0.638 -> `gemv_q8_qsplit_f32x_shared` 0.507 |
| indexer | 0.27 [18] | 0.27 [18] | 0.01 | untouched |
| qsa_attention | 0.16 [24] | 0.16 [24] | 0.04 | untouched |
| router | 0.66 [70] | **0.48 [28]** | 0.07 | `moe_dense_f32_gemm_row_staged` x56 0.554 -> `moe_dense_f32_gemm_row_rows` x14 0.367 |
| shared_expert | 1.11 [126] | **0.60 [42]** | 0.08 | `gemv_q8_pair_f32x` x56 0.670 -> `gemv_q8_pair_f32x_rows` x14 0.362; `gemv_q8_rows_f32x` x56 0.397 -> x14 0.197 |
| routed_experts | 3.49 [104] | 3.48 [104] | 0.80 | untouched (W7's grouped rows form) |
| hyper_write | 0.05 [14] | 0.05 [14] | 0.00 | untouched |
| **total device** | **14.11 [627]** | **11.32 [424]** | **1.535** | **-203 launches** |

The four ranks' totals, four rows: **48.59 -> 38.72 ms device**; two rows **31.30 (W7's
recorded 2-row table) -> 27.90**; so the device marginal row **8.6 -> 5.4 ms** (W7's own 4-row
total of 47.02 against its 31.30 reads 7.9 -> 5.4; the 1.5 ms between my 4-row total and
theirs is the same co-tenant spread their §5.1 notes). (`audit-c-k1.log` is the two-row table;
the 2-row `inputs` row is 0.438 ms — the head band's shared kernel costs the same at two and
four rows, 0.40-0.41 ms.)

### The step-by-step marginal (each commit measured on the same box)

| tree | rank-0 device 2 / 4 rows | verify walls k=1..4 ms | marginal wall (linear) |
|---|---|---:|---:|
| W7-ROW merged (`9a18239`) | — / 14.11 [627] | 28.89 / 36.91 / 43.16 / 54.12 | 8.41 |
| `ec7939d` + `a80c0bd` (the brief's four items) | 8.56 / 12.67 [424] | 28.10 / 35.91 / 42.31 / 51.81 | 7.90 |
| `7d74a9a` (gdn projections band-share) | 8.30 / 11.48 | 27.56 / 33.72 / 38.64 / 46.10 | 6.18 |
| `2bd2a7c` (qsplit band-share) | 8.25 / 11.32 | 27.10 / 33.06 / 38.09 / 45.51 | 6.14 |
| `8e30cd2` (hyper five-row tile) | 8.25 / 11.32 (5 rows 13.24) | 27.10 / 33.06 / 38.09 / **43.45** | **5.45** |

Wall arms: `INFERNO_MTP_K=1..4 INFERNO_MTP_VERIFY_STEPS=24 INFERNO_MTP_VERIFY_DIGEST=0
INFERNO_GUARD_BANDS=0`, rank 0's median verify wall from `mtp_verify` (`arm-c-k*.log`,
`arm-d-k4.log`); the load at each arm is in those logs (1.7-3.7). The refill sequence
(`(k+1)` unassisted steps against the round) gives the same ordering: 1 -> 4 rows reads
8.4 / 7.9 / 7.7 in W7's run.

---

## 3. What was measured and **not** taken

* **Band-share on the small f32-activation projections** (attention `k`/`v`/`o` 1.3-6.5 MB,
  the shared expert's `down`): `gemv_q8_rows_shared_f32x` was built, its bit-identity test
  passed (0 of 1280 / 2560 / 12800 / 600 words), and it was **slower**: `gemv_q8_rows_f32x`
  0.371 -> 0.510 ms at four rows (9 launches, rank 0), 0.233 -> 0.280 at two. The row-batched
  form's grid is `(n / 32, rows)` - 16 blocks a row for `k`/`v` - so its extra blocks buy
  parallelism a single band block cannot have on 36 SMs, and the repeated weight read is
  L2-served at these sizes. Reverted (kernel, launcher and test removed); the band-share is
  taken only where the weight stream is DRAM-bound (the 155 MB head band, the 57 MB/layer GDN
  projections, the 31.5 MB `q_proj`).
* **The GDN `gdn_decode_reg_state` state traffic as a lever**: the head's 3.1 MB state tile is
  L2-resident between the per-row launches, so folding four launches into one (state loaded
  and stored once instead of four times) saved only 0.05 ms on rank 0 (0.496 -> 0.446). The
  rows kernel's 0.446 ms at four rows is ~0.08 ms/row of *sequential* compute - the recurrence
  cannot be parallelised over the rows, and that is inherent.

---

## 4. Gate commands (all run on the final tree)

```
# the identity gate, guard bands on (default) and digests on
INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 \
 INFERNO_MTP_VERIFY_STEPS=16 tools/gpu-lock.sh cargo test --release --test mtp_verify -- --nocapture

# the layer-cost audit (recorded forward = #11)
INFERNO_MODEL_DIR=... INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_DIGEST=0 \
 INFERNO_MTP_VERIFY_STEPS=8 INFERNO_GUARD_BANDS=0 INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 \
 INFERNO_LAYER_COST_SKIP=10 tools/gpu-lock.sh cargo test --release --test mtp_verify -- --nocapture

# the wall arms
INFERNO_MODEL_DIR=... INFERNO_MTP_K=1..4 INFERNO_MTP_VERIFY_STEPS=24 INFERNO_MTP_VERIFY_DIGEST=0 \
 INFERNO_GUARD_BANDS=0 tools/gpu-lock.sh cargo test --release --test mtp_verify -- --nocapture

# k = 0 identity
INFERNO_MODEL_DIR=... INFERNO_DET_CONTEXT=16384 INFERNO_DET_RUNS=2 INFERNO_GUARD_BANDS=0 \
 INFERNO_SHARD_LOAD=1 tools/gpu-lock.sh cargo test --release --test real_determinism -- --nocapture
INFERNO_MODEL_DIR=... INFERNO_DECODE_IDS=1 INFERNO_SHARD_LOAD=1 tools/gpu-lock.sh \
 ./target/release/perfbench --scenario decode --dense-mode layer-split --context 4096 --steps 64 \
 --samples 6 --warmup 1

# shards
tools/gpu-lock.sh bash -c 'cd core && zig build test-gemm-gemv'
tools/gpu-lock.sh bash -c 'cd core && zig build test-moe'
tools/gpu-lock.sh bash -c 'cd core && zig build test-attn-ew'
tools/gpu-lock.sh bash -c 'cd core && zig build test-gpu-support'
tools/gpu-lock.sh tools/lane-gate.sh
```

Logs: `.agents/notes/w8-row2/` (`before-audit-k3.log`, `after-audit-k1/k3.log`,
`audit-b-k1/k3.log`, `audit-c-k1/k3.log`, `audit-d-k4.log`, `arm-b-k*.log`, `arm-c-k*.log`,
`arm-d-k4.log`, `gate-k3-*.log`, `k0-*`, `test-*.log`, `lane-gate-final2.log`).

---

## 5. Where the remaining 5.45 ms/row is, priced

Rank 0's per-row marginal (`(4 rows - 2 rows)/2`, `audit-c-k1/k3.log`), and x4 for the
whole-model wall the four ranks serialise:

| term | rank 0 /row | x4 | note |
|---|---:|---:|---|
| routed experts | 0.80 | **3.20** | of which **2.2 is the floor**: 0.93 GB of extra expert slabs at one card's 427 GB/s. The family already reads at 68-82 % of the roofline (`gemv_nvfp4_f32_split_grouped_*_rows`, W7-ROW); the remaining ~1.0 is the extra experts' launch cost |
| hyper_read | 0.24 | 0.95 | `ew_hyper_up_bf16_rows` 1.19 ms + `down` 0.72 at four rows: **a kernel-efficiency term, not a rows term**. The up phase streams 6.55 MB at 154-218 GB/s of 427 (104 registers, 2 blocks/SM, 33 % occupancy; `cuobjdump -res-usage`); the down phase re-reads `normed` (26 MB of L2 at four rows) once per output row (324 one-warp blocks). Either fix is an occupancy/reduction rewrite, and vectorising the loads (16 B a lane instead of 2 B) changes the per-lane summation order - a KLD arm, not an identity one |
| qsa_projections | 0.19 | 0.74 | `gemv_q8_qsplit_f32x_shared` 0.507 + the small `gemv_q8_rows_f32x` 0.371 (which the band-share **loses** on, §3) |
| gdn | 0.15 | 0.60 | `gemv_q8_rows_shared` 2.026 ms is now the one-read floor of 630 MB of GDN projection weights (311 GB/s); the rest is `gdn_decode_reg_state_rows` 0.08/row - the recurrence's sequential compute |
| shared_expert | 0.08 | 0.33 | the pair and down rows launches; L2-resident weights |
| router | 0.07 | 0.29 | `moe_dense_f32_gemm_row_rows`: the weight is read once but the one-thread-a-column chain is 26 us a launch against 9.9 for the one-row kernel - the rows kernel is chain-bound, and a thread a (column, row) would win ~0.15 ms at four rows |
| indexer / attn / ple / head | 0.01 | 0.05 | — |
| **total** | **1.54** | **6.14** | the measured four-rank wall marginal is 5.41-5.50 |

**So `<= ~4 ms/row` cannot be reached by rows forms at all**: the routed floor alone is 2.2
and the non-routed terms that are *not* weight re-reads (hyper 0.95, the recurrent state 0.32,
the routed excess 1.0, the small-projection parallelism 0.74) sum to ~3.0 more. The next
lever with a real number is the routed family's excess (its launch count at four rows: 104
launches on rank 0) and the hyper kernels' occupancy; neither is a verify-rows mechanism.

---

## 6. Open risks

1. **The band-share's win depends on the weight being DRAM-bound.** Measured: it wins on the
   head (155 MB), the GDN projections (630 MB a rank) and `q_proj` (94 MB a rank) and loses on
   the 1.3-6.5 MB attention `k`/`v`/`o` and shared `down` (§3). The threshold is the L2, and
   `gemv_q8_rows_shared_block` asserts `rows <= gemv_shared_tokens_max` (5, the decode form's
   bound); a `mtp_rows_max` above 5 would refuse rather than run.
2. **`gemv_q8_rows_shared_block` carries `gemv_shared_tokens_max` accumulators a lane with a
   `if (t < m)` guard**, so a slot past `m` costs a branch: at 2 rows the GDN projections read
   their weight once but pay 5 slots' worth of guarded branches, which is why
   `gemv_q8_rows_shared` (2.026 ms) is slower than `gemv_q8_rows` at **one** row (1.55). A
   template on `m` (2/3/4/5) would remove the branches; not measured.
3. **`moe_dense_f32_gemm_row_rows` is chain-bound** (one thread a column walking m rows
   serially): 0.367 ms at four rows against 0.554 for four one-row launches. A thread a
   (column, row) would use the spare 88 threads a block; not built.
4. **`gemv_q8_rows_shared_f32` rounds to bf16 and widens** (`store_bf16_row`'s f32 spelling):
   the head's logits are the bf16 word, which is what the row-batched head launch and the
   widen it replaced wrote. `gemv_q8_qsplit_f32x_shared` writes the raw accumulator, as
   `gemv_q8_qsplit_f32x` does. The two families differ by exactly that rounding and
   `gemv_q8_shared_store<Out, rounded>` is where it is stated.
5. **The wall arms were taken at load 1.7-3.7** (another lane built during the k = 1 arm of
   step B). The control step's own median read 62-66 ms in the clean arms and 87 / 126 ms in
   two of them; the verify walls agreed across repeats to ~0.4 ms, and the device deltas are
   the robust quantity.
6. **`tokens == 1` is the shipped launch everywhere**: the `decodeForm(tokens) and tokens > 1`
   guards keep `launchDecodeRows`, `launchGdnDecodePrologue`, `gemv_q8_rows`,
   `gemv_q8_rows_f32`, `gemv_q8_rows_tiled_f32`, `gemv_q8_qsplit_f32x_rows`,
   `moe_dense_f32_gemm_row_staged`, `gemv_q8_pair_f32x` and the one-token hyper split on the
   k = 0 path (verified: §1's digest and ids).
7. **I-043 did not fire** in any run of this lane.
