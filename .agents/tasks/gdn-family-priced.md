# The GDN family, priced: every byte-identical term is now ≤1.9× off a floor, and both ≥1.5× terms are arithmetic

2026-12-15, lane `gdn-family` (component push, the largest remaining gap). Family on the shipped tree:
**3,004 ms Σ of ~10,300 Σ device** — projections ~1,600, scan 1,065, conv/prepare 252, gate+norm 88 —
against basalt's 417 ms a 12-layer stage (~1,668 Σ), i.e. **1.8×**. This lane's deliverable is a
*price on every remaining term*, not an arm: **no byte-identical arm in the family clears 1.5×, and
both arms that would are arithmetic changes the KLD gate can no longer measure.** One measurement was
made and one hypothesis retired; both are below.

Gate for anything here: arithmetic changes are **KLD ≤ 0.05568**, and the shipped tree reads
**0.05564** (margin **0.00004**); a pure move is **byte-identical** (`3817c4a7752d9132` /
`fcb9ded94cf95932`).

---

## 1. Measured and refuted today: the scan's shared-memory bank pads

The tensor-form lane (`gdn-tensor-core.md` §2d) closed with a named next arm: *"the next arm is the
state update's operand layout (a transposed `vnew` stage, or a padded `vnew_stride`), not the idea."*
It is **flat**, and the reason it is flat is the useful part.

`tools/bench/gdn_prefill_shape.cu` (which `#include`s `core/src/kernels/gdn.cu`, so an arm is a
constant in the engine's own body), production shape 16,384 tokens × 48 v-heads, 20 iterations,
exclusive lock, one build an arm, buffer/cache 58 GB, load 1.5–2.2:

| arm | shared B | `gdn_prefill_mma` | vs ship |
|---|---:|---:|---:|
| ship (`vnew_stride = v_cols+1`, `ut_stride = 64`) | 100,608 | **29.842** | — |
| `vnew +2` (stride 66) | 100,864 | 29.825 | −0.06 % |
| `vnew +4` (stride 68, conflict-free by hand) | 101,376 | 29.825 | −0.06 % |
| `ut +2` (stride 66) | 101,120 | 30.110 | **+0.90 %** |

Controls on the same binaries: shipped FFMA `gdn_prefill` **44.546** ms against the recorded 44.452
(−0.21 %), and `gdn_prefill_mma` 29.842 against the recorded 29.812 (+0.10 %), so the invocation and
the tree are confirmed and the four rows are attributable (rules 16, 17).

The counters say why the pad cannot pay. `ncu`, one launch at the same shape:

| counter | value | reading |
|---|---:|---|
| instructions | **4.875e9** | **2.33× its own instruction floor** (4.875e9 / 144 schedulers / 2.64 GHz = **12.8 ms**) |
| pipe split | ALU **1,646e6 (34 %)** / FMA 1,378e6 (28 %) / LSU 834e6 (17 %) / XU 388e6 (8 %) / tensor **94e6 (1.9 %)** | the tensor pipe carries 1.9 % of the stream and is 25.1 % busy |
| shared wavefronts | 1,487.9e6, of which **642.9e6 load conflicts + 61.3e6 store conflicts** | 1.9× the wavefronts the operand reads need |
| warp state | 9.31 cycles per issued instruction: short scoreboard **2.33**, wait 1.44, **MIO throttle 1.33**, math-pipe throttle 1.16, not_selected 0.62, long scoreboard 0.54, barrier 0.52 | issue-limited with 16 warps of 48; shared traffic is *latency the warps already hide*, not throughput |

So the 642.9e6 redundant wavefronts are real and free to remove, and removing them buys 0.06 %: the
term was never the banks. **Retired: "the state update's operand layout is the next arm".** There is
also no room to chase it — 101,376 B is the per-block dynamic limit and the shipped kernel asks
100,608, i.e. 192 floats (768 B) free, exactly `vnew +4`.

## 2. Priced from floors: what is left where the family actually lives

Floors are arithmetic from the shapes (bytes ÷ 448 GB/s, instructions ÷ 144 × 2.64 GHz), against the
recorded per-rank device table (`DEVICE-REGIONS.md` §1, `NIGHT-QUEUE.md` 12:30). Bytes are per
**linear layer at 16,384 tokens**, which is what "per layer" means on a rank.

| sub-region | Σ device | floor | achieved | ratio | what the remaining term is |
|---|---:|---|---:|---:|---|
| **projections** | ~1,600 | 2.24× its **instruction** floor; L2 1.003× of its byte floor | 48.07 TF = 21.9 % of the 219.37 TF int8 rung | **1.7× off its instruction's ceiling** | **the fold**: 4 ops per 32-MAC block per output element, **57.3 % of the instruction stream**, 64 of 72 registers, 28 warps of 48 |
| **scan** (`gdn_prefill_mma`) | 1,065 | 12.8 ms a launch (above) | 29.86 ms a launch = 1.82 µs/token/layer | **2.33×** | ALU+FMA for the hi/lo split of three `m16n8k16` stages, plus the serial 64-row solve and the register intra-chunk output |
| conv/prepare/decay | 252 | **3.77 ms a layer** (1.690 GB: conv in/out + prepare's q,k f32 + v f32 + gates) | 7.05 ms a layer (91.7 / 13) | **1.87×** | byte-bound, 1.87×; the block geometry is one tiny block a row (327,680 blocks a 4,096-token slice, 128 of 256 threads live, 2 barriers) |
| gate+norm | 88 | **1.35 ms a layer** (0.604 GB) | 2.47 ms a layer (32.1 / 13) | **1.83×** | byte-bound, 1.83×; 4,096 blocks of 128 threads for a 128-wide row |

Read across: **every sub-region except the projections is a byte-bound or issue-bound kernel already
inside 2× of a floor, and the two that are not are pinned by arithmetic, not by code.** A perfect
byte-identical rewrite of the whole byte-bound half of the family (340 ms Σ) is worth −160 ms Σ at
best, ≈1 % of the 5,465.994 ms wall.

## 3. The two ≥1.5× terms, and why neither is a lane

**3a. The projections' fold is a property of the weight format, not of our code.** Per-32-block int8
(`Q8_1`) makes the accumulator read out and folded **80 times per output element** (k = 2,560 / 32).
The only structure that deletes it is fold-free accumulation — one per-output-row weight scale plus a
per-token activation scale, so the int32 accumulator runs the whole `k` and folds once. Priced in
`compute-gap.md` §4 at **1.25–1.35×** (1.15× arithmetic + 1.10× occupancy 28 → 40 warps), i.e.
1,415 → ~1,080 ms of Σ and −400 ms of Σ overall. **It requires the offline dense requant, a new weight
format in the loader, and a KLD arm** — it is a quantisation-granularity decision (rule 39: their GDN
runs the same rule without a fold at all, so this is "our mechanism is worse in kind", which is
replacement, not hill-climbing).

**3b. The scan's ≥1.5× routes reassociate arithmetic.** The tensor conversion took the two phases that
were contractions; what is left is (i) the 64-row forward substitution, which is *serial by
construction* and whose blocked/MMA form reassociates the solve, and (ii) the third hi/lo pass, which
is the precision the 2^-18 split buys. Both are KLD arms (`gdn-tensor-core.md` §2c already says so: *"a
blocked tensor-core solve reassociates it further and is a second KLD arm"*).

**3c. The one structural term left in the scan does not reach 1.5× either — and it was priced out
rather than built.** The 64×64 UT matrix
(`row_out`) of a chunk depends only on `(key_head, chunk)`, and **six blocks recompute it** — 3
v-heads × 2 column splits per key head — so 5/6 of it is redundant. Its price, from two measured
arms plus the recorded FFMA ablation: the FFMA dot phase is 10.82 ms and the tensor form saves a
measured **6.74 ms** (`mma_state` 36.581 → `mma` 29.842), so the tensor dot costs **4.08 ms** and 5/6
of it is **3.40 ms**. Against that: the matrix is 16 KB a (key-head, chunk), so the consumer reads
6 × 16 KB per (key, chunk) = **393 MB a 16,384-token launch**, and the producer is a launch of its own.
At the engine's 4,096-token slice the scratch is 16.8 MB (L2-resident, ~0.3 ms) with a ~1.0 ms
prepare kernel → net **−2.1 ms = 1.08×**; at a whole 16,384-token launch the scratch is 68 MB and the
reads come from DRAM (~0.9 ms) → **1.05×**. Below the bar for a new entry point, a new arena buffer
and its sizing tests. Not built, deliberately: this is the item the lane was pointed at first.

**3d. The byte-identical crumbs, priced and unbuilt** (both found by earlier lanes, neither built):
the `q8HeadPlane` hoist (one quantise for `in_proj_qkv` + `in_proj_z` instead of two, byte-identical,
`md5 a5da58caee6052514aae96fb12115030`) = **−144 launches, −15.7 ms Σ**; and the 48-wide `b`/`a` pair
(`gemv_bf16_rows_tiled`, 288 launches × 192 µs = 55.4 ms at 5.2 TFLOPS) concatenated at load into one
launch = **~−27 ms Σ**. Together **−42.7 ms Σ = 0.4 % of the region and 0.1 % of the wall** — inside
the shipped wall's own p10–p90 spread.

## 4. The gate is the binding constraint, and that is the finding

| | value |
|---|---:|
| KLD bar (rule 20) | 0.05568 |
| shipped tree (`INFERNO_HYPER_SINGLE=1`, `ef5e0e2`) | **0.05564** |
| **margin left** | **0.00004** |
| the control's own run-to-run spread on the recorded invocation | **0.00003** (0.05490 against 0.05493) |
| the GDN tensor-form arm's cost, as the calibration of "a small reassociation" | **+0.00001** |

The remaining GDN wins are all in the class that costs more than 0.00001 — a *format* change, not a
reassociation — and a margin of 0.00004 is below the harness's own resolution. **An arm run today
against this margin could not distinguish pass from fail**, so no KLD arm in this family should be run
until either the bar moves or margin comes back from somewhere else. That is an operator decision, not
a lane decision, and it is the reason this lane stops at the price.

## 5. Built: the byte-bound half's biggest kernel, `model_gdn_prepare` (measured, byte-identical)

`model_gdn_prepare` was 4.29 ms a layer against a 2.25 ms byte floor, and the cause was the block
shape rather than the traffic: **256 threads for a 128-wide row** (half of every block had no element)
and **a block a row** — 327,680 blocks for a 4,096-token slice, each moving 768 B across two barriers.

The change: a block is now `prepare_rows_per_block` (4) row groups of `prepare_threads_per_row` (128)
threads, which is the shipped per-row geometry one group down — a value a thread, a butterfly a
row-warp, one thread summing the row's four partials in ascending order. (The old 8-entry scratch added
four zero partials to that sum; `x + 0.0f` is exact for the non-negative sum of squares, so the tree is
the same tree.) Both barriers are outside every predicate, because `2 * tokens * k_heads` is not always
divisible by 4 and a block can hold a query row beside a value row.

`tools/bench/gdn_prepare_shape.cu` (new) is the A/B and includes `glue.cu`, so
`-DGDN_PREPARE_ONE_ROW_A_BLOCK` builds the geometry this replaces **from the same header**. Production
shape, 4,096 tokens, 20 iterations, exclusive lock, one build an arm:

| arm | launch | achieved | q / k / v digest |
|---|---:|---:|---|
| shipped (`a block a row`, 256 threads) | **1.0693 ms** | 235.3 GB/s | `7a6e5bb896da40f5` / `6c31de221e177986` / `7af556d346425705` |
| **packed (4 × 128)** | **0.7730 ms** | **325.6 GB/s** | `7a6e5bb896da40f5` / `6c31de221e177986` / `7af556d346425705` |

**−27.7 % = 1.383×**, same bytes from both builds, and the kernel now runs at 73 % of the 448 GB/s floor
against 53 %. Arithmetic unchanged, so the gate is byte identity, and it was taken twice:

- **engine**: `real_determinism` on the real checkpoint prints `ROW-DIGEST e618d9778d7560f1` at 16,384
  tokens **on both trees** (the shipped kernel and this one, separate builds, separate runs).
- **engine device table** (one recorded forward, `INFERNO_LAYER_COST=1 INFERNO_LAYER_FAMILY=1`, rank 0,
  per 16,384-token chunk, 52 launches): `model_gdn_prepare` **55.778 → 41.030 ms (−14.748 ms, −26.4 %,
  the isolated −27.7 % confirmed at engine scale)**. Every neighbour is flat, which is the control that
  the run is attributable: `gdn_conv` 35.2 → 35.268, `gdn_gate_norm` 32.1 → 32.084.

**The wall**, `tools/longwall.sh`, 6 samples + 12 warm-ups, chunk 16,384 / walk 4,096 / context 262,144 /
past 49,152 / split `17/11/9/11` / mass, whole box locked, `dropped=0 untimed=0` on all four ranks,
load 1.85 / 2.31 / 2.10 before:

| arm | wall median | p10 / p90 | t/s |
|---|---:|---|---:|
| shipped (`ef5e0e2`, recorded) | 5,465.994 ms | — | 2,997 |
| **this tree** | **5,441.539 ms** | 5,440.404 / 5,443.931 | **3,011** |
| delta | **−24.455 ms = −0.45 %** | arm's p90 is 22.1 ms below the control's median | +0.47 % |

Σ: the family loses **−57.4 ms of cluster Σ** (55.778 → 41.030 on rank 0 at 13 of 48 layers, ×48/13),
and the wall keeps −24.455 of it, i.e. the saving on the max rank lands at leverage 1.0 and the last
stage's wait gives back nothing measurable at this size — the opposite of the scan's arm, where the
pipeline carried 78 ms of wait with it. Two wall arms before this one were **voided** and are not
quoted: `gdn-prep2` on `fingerprint-changed: git.head 2ca4a096… -> 117da1e7…` (another lane's docs
commit landing mid-run) and `gdn-prep3` on `load_average.one 1.400 -> 1.960`.

One core red stands on this tree and it is **not** this change: `kernels.elementwise.test.the MMA
prefill block tracks the fused hyper-connection to the split bound` (`mma_tolerance` 1.0e-4), the
`ef5e0e2` hyper single-term flip's red that `walk-depth-2026-12-15.md` records from its 13:49 gate.
`zig build test` is otherwise 378/397 passed, 18 skipped, and the GDN and glue suites are green.

## 6. Owed to the operator: the two arithmetic arms, blocked on margin

Recorded here so the next reader knows exactly what the 0.00004 margin is costing.

| arm | price | why it cannot be run today |
|---|---:|---|
| **fold-free accumulation on the GDN projections** — per-output-row weight scale + per-token activation scale, one int32 accumulation over the whole `k`, fold once | **1.25–1.35× = −400 ms of Σ** (1,415 → ~1,080 ms of tile), plus 7 blocks/SM → the shared-memory cap of 10 (28 → 40 warps) | a coarser weight quantisation: needs the offline dense requant, a new weight format in the loader, and a **KLD arm against 0.05568 with 0.05564 shipped** |
| **the scan's serial 64-row solve on a blocked / tensor-core form**, or **dropping the hi/lo third pass** | the phase is 7.68 ms of the launch (FFMA ablation); an MMA solve is the largest single remaining term in the scan | both reassociate the arithmetic; the same 0.00004 margin |
| the bar itself | — | 0.05568 − 0.05564 = **0.00004** against a control whose own two runs read 0.05490 and 0.05493 |

## 7. Recommendation, in the order the prices put them


1. **`gdn_gate_norm` next, and it is the last kernel repack of the same class**: 32.084 ms a recorded
   forward on rank 0, 1.83× its 1.35 ms-a-layer byte floor, same disease (a block a token, 128 threads,
   `gdn_block_sum`'s block-wide tree). It is the same edit as §5 with a row-group-scoped block sum and
   one caveat: `gdn_gate_norm_row` is shared with `gdn_decode`, whose block is 1,024 threads, so the
   row-scoped form has to take `local_tid` / `local_threads` and decode keeps passing the block's own.
   Priced at ~−0.7 ms a layer = −9 ms on rank 0 = −33 ms of Σ.
2. **The two crumbs in §3d** (−42.7 ms of Σ, both byte-identical, both already proven by the lane that
   found them: the `q8HeadPlane` hoist's md5 pair, and the 48-wide `b`/`a` concatenation at load).
3. **Do not build** the §3c scan dedup (1.05–1.08× for a new entry point and 16.8–68 MB of scratch).
4. **The margin decision (§6) gates the family's only ≥1.5× term.** Until it is answered, the GDN
   projections cannot be replaced, only tuned, and rule 39 says tuning a worse mechanism is not the win.
5. Leave the scan alone otherwise: 2.33× of its *instruction* floor with 34 % of that stream in address
   arithmetic, and every structural cut from here is a KLD arm.

## Provenance

| arm / instrument | command | result |
|---|---|---|
| pad A/B (4 arms, one build each) | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 <build> 20 --tokens 16384` | table §1; committed as `ee01737` |
| counters | `ncu --kernel-name regex:gdn_prefill_mma$ --launch-count 1 --metrics …` | table §1 (bank conflicts, pipe split, warp state) |
| family device table | `DEVICE-REGIONS.md` §1, `NIGHT-QUEUE.md` 12:30, `compute-gap.md` §"The GDN projections" | projections 1,600 / scan 1,065 / conv 252 / gate 88 |
| benches already in tree | `tools/bench/gemv_gdn_projections`, `gemv_mma32_tile`, `gdn_prefill_shape` | the projection rates and the tile table |
| clocks / state | SM 2.64–3.0 GHz, DRAM 15.30 GHz, `buff/cache` 58 GB, load 1.5–2.2, whole box locked per arm | |

**Two wall runs were voided and are not quoted** (`gdn-prep2` `fingerprint-changed: git.head`, `gdn-prep3`
`load_average.one 1.400 -> 1.960`), and **one family instrument run was voided** and is not quoted: the family instrument (`INFERNO_LAYER_COST=1
INFERNO_LAYER_FAMILY=1`) came back `outcome=Void code=fingerprint-changed: load_average.one changed
2.200 -> 1.570` — another lane's process ended mid-run — so its layer rows describe a co-tenant and
its wall is not a number.
