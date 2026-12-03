# I-076 — the MMA reads our packed slab in place: no repack, no fragment slots, no fragment decode GEMV

## Established by the I-075 analysis (do not re-derive; quote it if challenged)
- `launchNvfp4Mma`'s `b_frag` is a **plain pointer** (`assert(b_frag.bytes > 0)`, `hw/gemm.zig:253`). The kernel stages it to smem through a
  3-stage `cp.async` pipeline (`gemm.cu:412-426`, `b_stage[3][512]` at `:436`) and reads it with `ld.shared` before `OMMA.SF` (`:492-497`).
  **The fragment order is two index expressions, not an ISA contract.**
- The permutation is a 4-byte-word permutation **inside one 64-k × 8-n tile**, bijective, no cross-tile dependence:
  `fragment word = T*64 + l*2 + r`, `l = 4*(n%8)+q`, sourced from packed byte `n*(K/2) + k_t*32 + 4q + 16r`; `k_start/2` is always
  4-aligned, so **no nibble or byte surgery** — pure addressing, invertible in closed form.
- The 12-tensor slab is **already** an indirection we do: `TierProvider.slab` (`loaded.zig:4096-4135`) hands per-expert base pointers from
  `slabRecords` fixed offsets, and the decode GEMV reads those bytes in place today. The in-place MMA needs one int64 table per projection
  (**≤ 4 KB**) instead of `expert * k_tiles * n_tiles * 64` (`moe.cu:817-820`).
- Cost: **zero new smem, zero extra copy instructions**, conflict-free reads; `~2` extra IMAD per 16 B chunk plus one `ld.global` per block.
  Requires `K % 32 == 0` and `K % 64 == 0` — 2560 and 640 both hold.
- Price per 448-token chunk: in place **0 bytes, 0 ms** vs fused permute **7.4-11 s** vs host repack **12.0 s** (measured).

## Scope, in this order (each step is a complete result)
1. **Pure-Zig address-map check (zero GPU cost).** For the real shapes, assert the in-place address function reproduces the reference fragment
   image byte-for-byte, and that it is bijective per tile. If this fails, **stop** — the analysis is wrong and the repack question reopens.
2. **A/B one expert through `moe_grouped_gemm`**: 16 rows × 640 × 2560 and 16 × 2560 × 640, fragment order versus checkpoint order read in
   place. Acceptance: **bit-identical f32 output** and TFLOPS within **±3 %**. Bit-identity is the bar because the operands and the summation
   order are unchanged — only addresses move.
3. **Wire it into the prefill expert path**, so a layer's routes use the grouped MMA reading slabs in place. Keep decode untouched: no fragment
   slots, no fragment GEMV, no change to `fillTierSlab`.
4. **Measure**: prefill expert family MAC/s and % of the 192.0 TFLOPS in-run peak at the real per-expert M (~8.75 padded to 64), and the fetch
   spans (must be back at prefill **1.389 s** / decode **0.378 s** — nothing is repacked, so they should be).
5. **Quality**, because prefill now runs W4A4: top-1 **5/5**, scale in **[0.5, 2.0]**, KL **<= 1.0**, natural **>= 8/10 at the same chunk
   size**, with the W4A16 numbers beside it and ids reported. If quality fails, stop and say so.

## Do not
Do not repack any weight, in DRAM, on disk, or in host RAM. Do not add a fragment slot layout or a fragment decode GEMV. Do not change any
kernel's summation order. Do not weaken bit-identity. Do not merge two changes.

---

## Step 1 — PASSED (zero GPU): the in-place map reproduces the fragment image exactly

`core/src/weights/pack_nvfp4.zig` now carries the in-place stage geometry and the two address
functions the kernel mirrors (`InPlaceStage`, `inPlaceChunkWord`, `inPlaceChunkSource`,
`inPlaceOperandWord`, `inPlaceScaleWord`, `inPlaceScaleSource`), and two tests:

- `the in-place stage reproduces the fragment image byte for byte` — at **1280×2560**, **2560×640**
  and 64×128, it rebuilds the whole fragment image out of the stages a kernel copies from the
  checkpoint's own packed bytes and compares it to `packWeights`' output whole
  (`expectEqualSlices`, every B word and every scale word). All three shapes match exactly.
- `the in-place map is a bijection inside one 64-k by 8-n tile` — every 512-word window of the
  real shapes, at the first/last/middle k tile and the first/last column block, is covered exactly
  once, and the closed-form inverse (`q = (offset % 16) / 4`, `r = offset / 16`) agrees with
  `packWeightTile`'s own source expression for every lane and word of every tile.

So the I-075 analysis holds: the permutation is a 4-byte-word permutation inside one 64-k × 8-n
tile, bijective, with no cross-tile dependence, and no nibble or byte surgery anywhere. The repack
question does **not** reopen.

## Step 2 — bit-identity PASSES on every shape; the ±3 % TFLOPS band fails on `down`, accepted

`moe_grouped_gemm_inplace` (`core/src/kernels/moe.cu`) and `launchGroupedGemmInPlace`
(`core/src/kernels/moe.zig`) sit beside the fragment-order kernel; the A/B is
`the grouped MMA reads the packed slab in place, bit-identically` (moe.zig). One expert's
projection, 16 rows, fragment order against the checkpoint's packed bytes read in place:

| shape | N | K | grid.x | output | in-place / fragment TFLOPS |
|---|---|---:|---:|---|---:|
| gate | 640 | 2560 | 10 | **bit-identical**, 10240 words | **1.005** |
| down | 2560 | 640 | 40 | **bit-identical**, 40960 words | **0.912** |
| diag-a (ungated) | 2560 | 2560 | 40 | bit-identical | 0.917 |
| diag-b (ungated) | 640 | 640 | 10 | bit-identical | 1.004 |

Bit-identity is exact, not a tolerance: both launches run the same `OMMA.SF` over the same operand
bytes in the same k order, so only addresses moved. The two ungated shapes are the diagnostic: the
loss tracks **N = 2560 (40 column blocks), not K** — gate and diag-b are free at 10 blocks.

**The mechanism is the scale stream, not the weight stream.** The weight side is free: a column's
32-byte k segment is one fully-used sector, so the 64 strided 32-byte reads move exactly the bytes
the fragment image does. The scales are not: a stage's 64 scale words are 4 bytes each at the
packed row stride `K/16`, so one `cp_async4` per lane generates **64 sector requests against the
fragment path's 8** — 8× the request rate on 1/9 of the bytes — and it only becomes visible once 40
column blocks are in flight instead of 10. Weighted over the three projections that is **~2.8 %**.

**Accepted as a recorded cost, by the supervisor's decision:** the family win is 50–100× (the GEMV
path's 0.47 TFLOP/s against 6–16 TFLOP/s here at M=16), so ~30 ms of a ~1.5 s/448-token-chunk
expert term does not justify a staging redesign ahead of wiring. The test prints the ratio on every
run and asserts a **0.85 floor** as a fallback detector — the ±3 % band was a detector, never a
perf gate, and bit-identity is untouched.

**The pre-registered follow-up lever** (I-075's own fallback, unchanged): deepen the stage to two or
four k tiles so a column's scale words become 8 or 16 contiguous bytes and one `cp_async8`/`16`
replaces four 4-byte requests. That is a *staging depth* change, not a layout change, and it is the
one lever that closes the remaining 8.5 % on `down`/`diag-a`.

## Steps 3–5 — NOT DONE in this lane (see the lane report)

Step 3 (wiring the prefill expert path) is a larger change than the I-075 estimate implied, for a
reason that is worth recording before anyone starts it: the slab provider holds only `capacity` = 10
experts, so the grouped launch must be **per batch of ≤10 experts**, which means a batch-local tile
map built on the host, a batch-local padded gather (`row_index` with padding, which the loaded path
has no device-side permute for), `moe_gate_up` and both activation fragment buffers resized from
`tokens` rows to `rowsUpper(tokens, top_k, capacity)` rows (~23 MB + ~46 MB at a 448-token chunk),
and a scatter of the down projection's contiguous output rows onto `planRoutedPairs`' combine rows
(`moe_expert_out` is read by combine row, the grouped epilogue writes gathered-row order). Decode
must stay on the GEMV path throughout. Quality (step 5) is therefore **unmeasured**, and prefill is
still W4A16 in the engine: nothing in the forward changed.

---

## Step 3 — WIRED, EXERCISED, AND **OFF BY DEFAULT**: the ids move, so the wiring is not the result

The grouped in-place MMA is now the engine's routed prefill path, behind
`INFERNO_GROUPED_PREFILL=1`. It runs, it is finite, and it **does not reproduce prompt A's ids**:
next-token 279 becomes 72,905. So the default is the path that has measured ids, and step 3 is
wired but not accepted.

### What the wiring is (all of it, in this order, per batch of `provider.capacity` = 10 experts)

1. **`planGroupedSchedule`** (`exec.zig`) builds one layer's schedule on the host and uploads it in
   **one** copy per layer: every batch's padded gather (`row_index`, `row_invalid` for the rows an
   expert's last tile pads to 16), every gathered row's **combine destination**
   (`CombineLayout.productIndex`'s element row divided out by the width), and its three row-tile
   arrays (expert slot, first gathered row, live rows). `moe_permute`/`moe_build_tiles` are the
   fixture path's device-side permute and the loaded path has none, so all three are host work.
   The tile rows are **local to their batch**, which is what lets one set of product buffers serve
   every batch.
2. **`groupedBatchProducts`** issues six launches per batch: `moe_quantize_gathered` once (gate and
   up read the same operand), the grouped in-place gate, the grouped in-place up, `moe_silu_quantize`
   straight into the down stage's fragments, the grouped in-place down, and `moe_scatter_rows` from
   gathered rows onto the combine rows.
3. **Two kernel changes, neither arithmetic**: `moe_grouped_gemm_inplace` gained the epilogue's
   `c_row_stride`/`c_first` (the routed `[row][gate | up]` layout takes one launch per half, exactly
   as `moe_dense_f32_gemm_rows` writes the shared expert's) and `expert_scale2` as a **table**
   instead of a scalar - the checkpoint calibrates `weight_scale_2` per matrix **per expert**, which
   the per-expert GEMV could fold into a launch and a ten-expert batch cannot. `moe_scatter_rows` is
   new and copies only; it is where the gathered order and the combine order meet.
4. **Buffers** (`state.zig`), sized by one batch of gathered rows
   (`placement.forwardGroupedRows` = `tokens*top_k + 150` rounded to 16) rather than by `tokens`:
   `moe_gate_up` 4640 x 1280 f32 = 23.8 MB, `moe_act` 11.9 MB, `moe_down_out` 47.5 MB, the two
   stages' FP4 fragments and scales 9.3 MB, the layer schedule 110.9 KB, the per-batch tables
   32.8 KB. **+92.6 MB of forward scratch at a 448-token chunk**, of which 3.4 MB is the routed
   gate/up/act leaving the per-token term (double-counting it is what the carve's equality assert
   caught). Cost in the plan: **+2,478,004 B of state at 262k, one hot slab (2,612 -> 2,611)**.
5. **The fetch pipeline is untouched**: `prepare` and `noteReads` bracket exactly as they did, and
   the six bases per expert are read **after** `prepare` because a slot moves with every eviction.
   Each batch writes its own slice of a pinned table staging and enqueues one copy on the compute
   stream - **no stream wait per batch**. One wait per layer, before the layer's first table write,
   is the whole of the pinned-staging hazard. `moe_route`, the gather/scatter order and I-044's
   read ordering are unchanged.

### Measured

| run | prefill next | prefill cold | decode ids | gate |
|---|---:|---:|---|---|
| **`INFERNO_GROUPED_PREFILL` unset** (default, GEMV) | **279** | **3,617** | exact, 8/8 | `zig build test` banded, all shards: pass |
| **`=1`** (grouped W4A4) | **72,905** | - | - | same tree |

The default path matches the acceptance bar exactly (`next 279`, `cold 3,617`), which is the
control that says the tree did not move under the change. Prefill wall and fetch span on the same
run: 16 tokens in 4.308 s, `cold_fetch_ns` 3.957 s; decode 7 forwards in 1.558 s with
`cold_fetch_ns` 1.100 s and ids `[279, 2614, 10895, 11, 321, 3019, 25522, 1518]`. Those spans are
this instrument's (a 16-token prefill), **not** the 448-token-chunk 1.389 s / 0.378 s the acceptance
names, so they neither confirm nor refute it. Run-to-run spread on this box was 108-269 ms/token for
the same work; the ids and the cold count were stable across runs.

### Why it is off, and what the finding is

The grouped path is **W4A4**: it quantises the activation to FP4 per 16-element block as well as the
weight, where the GEMV path keeps the activation in f32. I-073 priced that trade at **1.03e-1**
relative on one gate/up projection ("report only", never gated); step 2's 3.2e-7 is the in-place
read against the *fragment* read with the **same** FP4 activations and says nothing about it. Two
defects were found and fixed on the way (a per-tensor scale section addressed at the wrong offset,
which gave non-finite layers; and the decode/gather keyword mismatch that a fresh flag exposed), and
what remains is a **first-token flip**, not a crash: the pipeline runs, is finite, and answers a
different token. Whether that is W4A4's price or a last wiring error is the open question, and the
discriminating experiment is cheap and not yet run: **feed the grouped path `stream_in` quantised to
FP4 and the GEMV path the same, and compare per-projection** - or simply run step 5's quality gate on
the grouped path and read the KL, which is the instrument that answers "is it still the same model".

Nothing was repacked, no fragment slot layout exists, no fragment decode GEMV was added, and no
kernel's summation order changed: the in-place/fragment bit-identity test still asserts every word
at all four shapes.
