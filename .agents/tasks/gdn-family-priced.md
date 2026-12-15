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

**3c. The one structural term left in the scan does not reach 1.5× either.** The 64×64 UT matrix
(`row_out`) of a chunk depends only on `(key_head, chunk)`, and **six blocks recompute it** — 3
v-heads × 2 column splits per key head — so 5/6 of it is redundant. Dividing it out needs a prepare
kernel and a global scratch (16 k-heads × 64 chunks × 16 KB = **17 MB** at the 4,096-token slice), and
it is byte-identical (the same numbers, read from global instead of shared). Its price, from two
measured arms plus the recorded FFMA ablation: the FFMA dot phase is 10.82 ms, the tensor form saves a
measured **6.74 ms** (`mma_state` 36.581 → `mma` 29.842), so the tensor dot costs **4.08 ms** and 5/6
of it is **3.40 ms → 29.86 → 26.5 ms = 1.13×**. Below the bar for a new kernel plus an arena buffer.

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

## 5. Recommendation, in the order the prices put them

1. **Ask for the margin decision before any further GDN work** (§4). The family's only ≥1.5× term is a
   dense-weight format change and it cannot be judged on a 0.00004 margin.
2. If the answer is "byte-identical only": take the **conv/prepare + gate+norm geometry repack** (1.87×
   and 1.83× off their byte floors, ~1 % of the wall, byte-identical if the l2-norm reduction tree is
   preserved — 128 threads a row, warp butterflies then four partials in order), then the two crumbs in
   §3d. Do **not** build the §3c dedup at 1.13× for a new kernel and 17 MB.
3. Leave the scan alone until the solve or the precision pack is on the table: it is at 2.33× of its
   *instruction* floor with 34 % of that stream in address arithmetic, and every structural cut from
   here is a KLD arm.

## Provenance

| arm / instrument | command | result |
|---|---|---|
| pad A/B (4 arms, one build each) | `tools/gpu-lock.sh env CUDA_VISIBLE_DEVICES=0 <build> 20 --tokens 16384` | table §1; committed as `ee01737` |
| counters | `ncu --kernel-name regex:gdn_prefill_mma$ --launch-count 1 --metrics …` | table §1 (bank conflicts, pipe split, warp state) |
| family device table | `DEVICE-REGIONS.md` §1, `NIGHT-QUEUE.md` 12:30, `compute-gap.md` §"The GDN projections" | projections 1,600 / scan 1,065 / conv 252 / gate 88 |
| benches already in tree | `tools/bench/gemv_gdn_projections`, `gemv_mma32_tile`, `gdn_prefill_shape` | the projection rates and the tile table |
| clocks / state | SM 2.64–3.0 GHz, DRAM 15.30 GHz, `buff/cache` 58 GB, load 1.5–2.2, whole box locked per arm | |

**One run was voided and is not quoted:** the family instrument (`INFERNO_LAYER_COST=1
INFERNO_LAYER_FAMILY=1`) came back `outcome=Void code=fingerprint-changed: load_average.one changed
2.200 -> 1.570` — another lane's process ended mid-run — so its layer rows describe a co-tenant and
its wall is not a number.
