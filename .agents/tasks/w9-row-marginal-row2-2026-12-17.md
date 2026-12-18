# W9-ROW — the marginal verify row re-audited and attacked: the routed group tile and the router's (column, row) thread

Lane W9-ROW (slot-19), 2026-12-18, base `33d33bd`. **No default flipped**: both changes are
inside kernels the decode-form rows path calls, `tokens == 1` keeps the shipped launches
(`k = 0` digest + ids re-measured, §5).

---

## 0. Verdict, in one paragraph

The 5.45 ms marginal verify row was re-audited **in situ on this tree** (the layer-cost table
reproduces W8-ROW2's to 0.1 ms: rank 0's 4-row device 11.25 ms, 2-row 8.24, marginal 5.32
device against 5.45 wall). Two bit-identical kernel changes went in: the routed grouped GEMV's
row tile was **2, so an expert serving three or four of a four-row verify's pairs read its whole
weight slab a second time** (`gemv_group_rows_tile` 2 -> 4, dispatch by the group's own row
count), and the router's row-batched exact GEMM walked `rows` dependent 2,560-long FFMA chains
on **one thread a column** while 120 of the block's 128 threads waited (now one thread a
(column, row), 74 registers, no spill). Device marginal row **5.32 -> 4.99 ms** (routed
2.68 -> 2.25, router 0.23 -> 0.03), wall **§3**. **The `<= ~3.5 ms` target is not met and the
audit says it cannot be met by bit-identical rows-form work**: the distinct expert slabs the
extra rows route to are **261.5 more a row across the four cards = 723 MB, i.e. 1.69 ms a row at
427 GB/s** of pure DRAM read, and the family already runs at 75-79 % of that roofline; the rest
is the per-row activation traffic of the
f32-activation dense families (hyper 0.81, qsa projections 0.71, GDN 0.46), which is a property
of the arithmetic, not of the launches. §6 prices what is left and what it would cost.

---

## 1. The audit, before, in situ

Instrument: `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1 INFERNO_LAYER_COST_SKIP=10`, recorded
forward = #11 (the first teacher-forced verify), `INFERNO_GUARD_BANDS=0
INFERNO_MTP_VERIFY_DIGEST=0 INFERNO_MTP_VERIFY_STEPS=8`, `INFERNO_MTP_K=1` (2 rows) against
`=3` (4 rows). Read the **family device ms**; the marginal is `(4 rows - 2 rows) / 2` a rank,
summed over the four ranks (14/12/10/12 layers).

### The four ranks' device time (ms)

| rank | 2 rows | 4 rows | marginal /row |
|---|---:|---:|---:|
| 0 (layers 0-13) | 8.24 | 11.25 | 1.505 |
| 1 (14-25) | 6.90 | 9.45 | 1.275 |
| 2 (26-35) | 5.89 | 8.26 | 1.185 |
| 3 (36-47) | 6.87 | 9.58 | 1.355 |
| **sum** | **27.90** | **38.54** | **5.32** |

The four-rank wall marginal on the same tree is **5.446** (k=1..4 arms, §3), i.e. the device sum
is the wall to within 2 %.

### The 5.32 ms a row, by family (x4 ranks)

| family | before /row | after /row | what it is |
|---|---:|---:|---|
| routed_experts | **2.68** | **2.25** | the extra rows' distinct expert slabs: 388 vs 231 a rank (rank 0), 1,073 MB against 639 MB; the family total runs at **72 %** of 427 GB/s before and **79 %** after the tile fix (the two GEMVs alone, without the combine, 79 % -> 83 %) |
| hyper_read | 0.750 | 0.805 | `ew_hyper_up_bf16_rows` 1.164 + `down` 0.685 ms at 4 rows, rank 0: 6.55 MB a launch at 157 GB/s (2 rows: 219); 104 registers, 4 blocks/SM (33 %) |
| qsa_projections | 0.710 | 0.710 | `gemv_q8_qsplit_f32x_shared` 0.507 (94.5 MB of `q_proj` in 0.507 ms = 186 GB/s) + `gemv_q8_rows_f32x` 0.367 (the k/v/o the band-share loses on) |
| gdn | 0.460 | 0.460 | `gdn_decode_reg_state_rows` 0.079/row (the recurrence is sequential in the row) + `gemv_q8_rows_shared` 0.053 (630 MB at 315 GB/s = 74 %) |
| shared_expert | 0.290 | 0.465 | `gemv_q8_pair_f32x_rows` + `gemv_q8_rows_f32x`; **see §4.3, an unexplained +0.175** |
| router | 0.230 | **0.025** | `moe_dense_f32_gemm_row_rows`: 0.366 ms at 4 rows against 0.162 at 2, one thread a column walking `rows` chains |
| qsa_attention + attn | 0.160 | 0.160 | `attn_prefill_row` x rows + the KV gather |
| indexer / inputs / ple / combine | 0.035 | 0.070 | — |
| **total** | **5.315** | **4.980** | |

---

## 2. What was built

| commit | what |
|---|---|
| `a909c09` | **the routed group tile is four rows, dispatched by the group's row count.** `gemv_nvfp4_f32_split_grouped_{gate_up_,}rows` held `gemv_group_rows_tile` activation rows a block and looped over a group's rows a tile at a time — and **a loop is a second read of the whole weight slab**. At a four-row verify 21 % of the distinct experts serve three or four rows (40 pairs over 27.7 distinct a layer, `experts=` in the audit), so one slab in five was read twice: 1,073 MB of distinct slabs became ~1,300 MB of reads. The tile is 4 and the dispatch is `m <= 1 -> body<1>`, `m <= 2 -> body<2>`, else `body<4>`, so a one- or two-row group stages and accumulates only the rows it has (the reason the tile was 2). Bound: the gate/up stage is `k = 2560` -> 11,520 B a row, **46,080 B for four, x2 = 92,160 <= 102,400** (rule 37); registers 87 -> 128 (two 256-thread blocks a multiprocessor, unchanged); the down stage is a quarter of it. |
| `a909c09` | **the router's row-batched exact GEMM: one thread a (column, row).** `moe_dense_f32_gemm_row_rows` gave one thread a column `staged_rows_max` (5) accumulators and walked `rows` dependent 2,560-long FFMA chains while the block's other 120 threads waited: 0.223 ms at 2 rows, 0.366 at 4. It now maps `tid` to `(lane_row = tid / staged_columns, lane_column = tid % staged_columns)` — 40 threads, each walking the identical chain over the identical staged tile and activation row, one accumulator, 81 registers with a 24-byte spill -> 74 with none. |

### Bit-identity (the gate the brief asks for)

* `gemv.zig` `the row-batched grouped nvfp4 gemv is bit-identical to one launch per expert and row`:
  5 group configurations (15 rows over 5 groups = 3 rows a group, 15 over 10, 1 over 1, 13 over 7,
  30 over 10) — **0 words differ**; the group row counts are `1 + g % 5`, so m = 1, 2, 3, 4 and 5
  are all covered (m = 5 still takes two passes: 4 + 1).
* `moe.zig` `the row-batched one-row GEMM is bit-identical to one launch a row`: 512 columns x
  rows 2/4/5, 160 columns x 3 rows, 2560 columns x 2 rows — **byte-identical**.
* The other two kernel targets (`test-gemm-gemv`, `test-moe`) green on the final tree.

---

## 3. The wall

`INFERNO_MTP_K=1..4 INFERNO_MTP_VERIFY_STEPS=24 INFERNO_MTP_VERIFY_DIGEST=0 INFERNO_GUARD_BANDS=0`,
rank 0's median verify wall from `mtp_verify` (`before-k*.log` / `after-k*.log`):

| tree | 2 rows | 3 rows | 4 rows | 5 rows | marginal (endpoints) | least squares |
|---|---:|---:|---:|---:|---:|---:|
| base `33d33bd` re-measured in situ | 27.057 | 32.809 | 37.324 | 43.396 | **5.446** | 5.353 |
| + `a909c09` | **26.685** | **31.640** | **35.322** | **41.433** | **4.916** | 4.79 |
| delta | -0.372 | -1.169 | -2.002 | -1.963 | **-0.530** | -0.56 |

The marginal is `(5 rows - 2 rows) / 3`, the definition W8-ROW2's 5.45 was read off. Load at each
arm (`/proc/loadavg` first field, recorded in the log with the EXIT): before 3.3 / 1.9 / 2.5 / 2.4,
after 2.0 / 2.6 / 2.4 / 2.1 — the box was quiet for all eight arms. W8-ROW2's recorded arms on the
same base were 27.10 / 33.06 / 38.09 / 43.45, i.e. the control reproduces to 0.1 % on the marginal.

**So the marginal row went 5.45 -> 4.92 ms (-9.7 %).** The 4-row arm is where both changes pay
most (-2.00 ms), which is what the audit predicted: the routed tile is only overflowed by the
three- and four-row groups, and the router kernel's chains only multiply with the rows.

---

## 4. What the audit says about the rest

### 4.1 The routed term is at the roofline, so the floor is the extra slabs themselves

Rank 0 owns 14 layers; the recorded forward's distinct experts (`experts=`) sum to **231 at two
rows and 388 at four** = 639 MB and 1,073 MB of slab. Against the card's 427 GB/s:

| tree | 2-row routed | floor | eff | 4-row routed | floor | eff |
|---|---:|---:|---:|---:|---:|---:|
| before | 1.89 | 1.50 | 79 % | 3.48 | 2.51 | 72 % |
| after | 1.84 | 1.50 | 81 % | 3.18 | 2.51 | **79 %** |

(The floor is the rank's distinct slabs x 2.7648 MB at 427 GB/s; `routed_ms` also carries
`model_moe_combine` 0.14 ms, which does no slab read.)

The marginal routed term across the four ranks is **(1,326 - 803)/2 = 261.5 slabs a row = 723 MB
-> 1.69 ms a row at 427 GB/s of pure DRAM read** (rank 0 alone: (388 - 231)/2 = 78.5 slabs =
217 MB = 0.51 ms), and the measured **2.25 is that plus the quarter the kernel does not reach the
roofline with** (the tile tail of a group the batch cut in three, and the two `h_to_d` table
copies a batch, 3.2 batches a layer at `batch_slots = 10` against 2.0 at two rows).

**There is no bit-identical change that removes those bytes.** The extra rows route to extra
experts; 28 distinct experts a layer at four rows against 16.5 at two is the router's own
arithmetic, and the family already reads each of them once. What is left of the routed term
(~0.5 ms a row of the 2.25) is the 17-21 % of the roofline: `grouped_fused_target_blocks` is
3 x 36 = 108 blocks a launch while the rows kernel holds **2** blocks a multiprocessor (128
registers), so a 100-block grid is 1.4 waves with a tail; and `batch_slots` is 10, so a four-row
layer's 28 experts issue three batches, each with two `h_to_d` table copies.

### 4.2 The f32-activation families' per-row cost is activation traffic, not launches

At the verify's rows the band-shared q8 kernels already read each weight once
(`gemv_q8_rows_shared` for the GDN projections is flat: 1.910 -> 2.017 ms from 2 to 4 rows).
What still grows with the rows is the **f32 activation** they read per weight:
`q8_shared_unit<float>` reads 16 floats (64 B) per 16 int8 weights for **each** row, so the
`q_proj`'s 31.5M weights are accompanied by 126 MB of activation reads a row a layer from L1 —
4 bytes of activation a byte of weight. Measured: `gemv_q8_qsplit_f32x_shared` 0.279 -> 0.507 ms
(3 launches, rank 0), the row growth 57 us a launch a row against a 18 us L1-bandwidth estimate.
Same shape for `gemv_q8_rows_f32x` (k/v/o) and the `ew_hyper_up` phase (the `lowrank` row is read
by every one of 2,560 column warps). **None of this is a launch or occupancy term**, and
vectorising the loads changes the per-lane summation order — a KLD arm, not an identity one.

### 4.3 The one unexplained reading

`shared_expert`'s `gemv_q8_pair_f32x_rows` read **0.366 -> 0.433 ms** at four rows on all four
ranks in the after-audit while its two-row reading is unchanged (0.248 both) — and its cubin is
**identical** (REG:40, same launches, same source line). This lane's changes do not touch that
kernel or any kernel before it in the layer. It is either a run-to-run/clock difference at four
rows or an L2-state effect of the changed routed traffic; a repeat would settle it, and the
`shared` after-number (0.465) in §1 carries it — **without it the after marginal is 4.80, not 4.98**.

---

## 5. Gates

All run on the final tree (`a909c09`), logs in `.agents/notes/w9-row/`:

```
# the identity gate: k = 3, guard bands ON (the default) and rollback digests ON
INFERNO_MODEL_DIR=... INFERNO_SHARD_LOAD=1 INFERNO_MTP_K=3 INFERNO_MTP_VERIFY_STEPS=16 \
  tools/gpu-lock.sh cargo test --release --test mtp_verify -- --nocapture
  -> ok, 17 control positions, 9 rounds an arm, ids 279,2614,10895,11,321,... on all four ranks

# k = 0 identity: determinism x2 and the 64-step decode chain
INFERNO_MODEL_DIR=... INFERNO_DET_CONTEXT=16384 INFERNO_DET_RUNS=2 INFERNO_GUARD_BANDS=0 \
  INFERNO_SHARD_LOAD=1 tools/gpu-lock.sh cargo test --release --test real_determinism -- --nocapture
  -> device top-1 279, ROW-DIGEST 0fbd2d6b82aea526 x2 (unchanged)
INFERNO_MODEL_DIR=... INFERNO_DECODE_IDS=1 tools/gpu-lock.sh ./target/release/perfbench \
  --scenario decode --dense-mode layer-split --context 4096 --steps 64 --samples 6 --warmup 1
  -> 19.833-19.867 ms/token, ids 279,2614,10895,11,321,3019,25522,1518,4237,866,1970,25,248046,...

# the kernel shards and the fast gate
tools/gpu-lock.sh bash -c 'cd core && zig build test-gemm-gemv'   # ok
tools/gpu-lock.sh bash -c 'cd core && zig build test-moe'        # ok
tools/gpu-lock.sh tools/lane-gate.sh                             # see below
```

`lane-gate.sh` on this tree: **zig fmt ok, ReleaseSafe build ok, device-free core shard ok
(49.5 s), quad-rank core group ok (91.1 s), `cargo build --release` ok** — and **`cargo fmt
--check` and `cargo clippy -D warnings` FAIL**, both on files this lane does not touch:
`host/tests/mtp_measure.rs:297` (`assert_eq!(pending, pending, ...)`, clippy `eq_op`) and
`:400` (collapsible `if`), and `cargo fmt` diffs in `host/src/engine/loaded.rs`,
`host/src/engine/mtp.rs`, `host/tests/mtp_draft.rs`, `host/tests/mtp_measure.rs`. **They are
pre-existing at `33d33bd`** — verified against the base blob:
`git show 33d33bd:host/tests/mtp_measure.rs | rustfmt --edition 2024 --check` reports the same
diff and the same two lines are in that blob. This lane's diff is three kernel files
(`core/src/kernels/{gemv.cu,gemv.zig,moe.cu}`), so it cannot have moved either step; the MTP-2
commits merged ahead of it did (`1822c05`), and fixing them is the MTP lane's edit, not a silent
patch from here.

The wall arms are §3's; the audits are §1's.

**No KLD arm.** Nothing here changes arithmetic: both kernels are bit-identical to the per-row
launches they replace (the tests in §2), and `k = 0`'s digest and id chain are unchanged. Rule 19's
digests are the instrument and they did not move; rule 20's KLD gate is for arithmetic changes and
there is none.

---

## 6. Where the remaining ~5 ms is, and what it would cost to go lower

| term | /row (x4) | kind | how it could move |
|---|---:|---|---|
| routed extra slabs | 2.25 | **1.69 is the DRAM floor** at 427 GB/s; the family is at 75 % of it on the marginal | nothing bit-identical: the bytes are the route. What is left is the 20 %: a batch capacity wider than `top_k` (fewer launches and table copies, 3.2 -> 1 batch a layer), and `grouped_fused_target_blocks` priced at the rows kernel's 2 blocks a multiprocessor rather than the one-row kernel's 3 |
| hyper_read | 0.81 | the up phase is latency-bound (10 dependent iterations, 4 blocks/SM at 33 % occupancy, 104 registers — the register count is the **5-row tile's**, since all three tiles are inlined into one kernel) | a `rows`-count-specialised entry point (2/3/4/5) would drop the 2- and 4-row paths to the one-token kernel's 80 registers (6 blocks/SM); predicted ~10-15 % of 0.81. Or an activation-bandwidth rewrite (KLD arm) |
| qsa_projections | 0.71 | activation bandwidth (4 B a weight a row) | a bf16-activation spelling of the band-share: arithmetic change -> KLD arm. W8-ROW2 measured the f32-activation band-share as *slower* than the row-batched form at these sizes |
| gdn | 0.46 | the recurrence is sequential in the row (0.32) + the projections at 74 % of the roofline (0.21) | the state tile is in registers with a 78-word stack spill, but the spill is only touched outside the row loop (prologue 0x970, epilogue 0xec20) — killing it saves the launch, not the row |
| shared_expert | 0.47 | 0.30 real + 0.175 unexplained (§4.3) | re-measure |
| everything else | 0.28 | attention rows, indexer, combine | < 0.1 each |

**So the marginal row's bit-identical floor is ~4.6-4.8 ms**, and a 3.5 ms row needs an
arithmetic change (a KLD arm) on the f32-activation dense families, or a mechanism that does not
exist today: a verify whose extra rows do **not** multiply the distinct experts read (e.g. a
drafter that proposes tokens for the same experts, or a per-layer expert-residency plan that
keeps the previous rows' slabs hot — the tier already finds them hot, so the floor is DRAM read
bandwidth either way).

---

## 7. Open risks

1. **The four-row register count is now exactly 128** (`gemv_nvfp4_f32_split_grouped_gate_up_rows`
   87 -> 128). Two 256-thread blocks a multiprocessor still fit, but a wider tile, or one more
   live value added to the body, drops the kernel to one block a multiprocessor, which rule 37
   says costs more than the traffic it saves.
2. **The `k = 4` (5-row) arm's own wall was re-run clean** (`after2-k4.log`, load 2.10, 41.433
   ms): the first attempt ran at load 26.4 and read 41.540, so the contaminated arm is not quoted.
3. **`gemv_group_rows_tile = 4` is mirrored in `gemv.zig`** (`group_rows_tile`) and the launcher
   sizes the dynamic shared bytes from it; a change to one without the other is a shared-memory
   overrun, not a compile error. The CUDA constant and the Zig constant are the only two places.
4. **The router kernel's thread mapping assumes `staged_columns * staged_rows_max <= staged_threads`**
   (8 x 5 = 40 <= 128), now a `static_assert`; `rows > 5` is refused by `dense_row_rows_max`.
5. **§4.3's +0.175 ms.** Unattributed; see there.
6. The wall arms ran while other lanes were building and measuring: the load of every arm is in
   its log (`EXIT=... load=...`) and the walls agree with the audit's device deltas. The eight
   quoted arms were at load 1.9-3.3. The wall arms ran under a **contended box** (§3 records the load of each arm); the control
   reproduced W8-ROW2's marginal to 0.1 %, but the after arms' absolute walls carry that spread.
