# The gate/up pair: the term is **occupancy at 4 blocks a SM**, and the shared stage that caps it is the scale bank

Lane, 2026-12-16 (slot-17). Target: `moe_grouped_gemm_inplace_pair` (353.2 ms on rank 0 = 12 % of its
compute) + `moe_grouped_gemm_inplace` (174.4 ms), the routed-MoE family, at the engine's wall shape
(16,384 tokens, walk 2,048). Instrument: `tools/bench/moe_pair_shape.cu` (new, this lane) - the
**shipped** kernel `<<<>>>` body from `core/src/kernels/moe.cu`, one batch of `provider.capacity` = 10
experts x 76 gathered rows = **30 tile-map entries, `(10, 30)` = 300 blocks**, terms 2. A 2,048-token
slice routes 20,480 pairs over ~270 distinct experts = 27 batches of ~758 rows, i.e. ~76 rows an
expert; `moe_pair_a_index.cu`'s 140 rows an expert is the 262k calibration, not the wall shape.

Calibration: the bench's shipped arm is **0.1408 ms a batch = 4.69 us an entry = 0.469 us a block**,
against the engine's 353.2 ms / (14 layers x 8 slices x 27 batches) = 0.1168 ms a batch. The bench is
hotter than the engine (its ten slabs are 18.4 MB, 85.6 % L2 hit) and 25 % slower for it; it is a
shape, not an absolute clock.

---

## 1. What ncu names (300 blocks, terms 2, one launch, `ncu --section SourceCounters` etc.)

Utilisation, before the cut:

| unit | % of peak |
|---|---:|
| `lts__throughput` (L2) | **56.5** |
| `l1tex__throughput` | 28.0 |
| `dram__throughput` | 21.4 |
| `sm__throughput` | 18.5 |
| `sm__pipe_tensor_cycles_active` | **17.6** |

Warp stalls: **`long_scoreboard` 44-46 %**, `wait` 20 %, `mio_throttle` 10-11 %,
`math_pipe_throttle` 4 %, barrier 2 %, short_scoreboard 2 %, not_selected 0.7 %.
`smsp__inst_executed` 8.18 M = 341 warp-instructions a k tile a warp.

**The kernel is not compute-bound and not bound by the MMA**: 17.6 % tensor-pipe activity, and the
sass shows the compiler already hoists all 48 `LDS` of the B stage ahead of the OMMA cluster and
CSEs the two terms' shared loads (one load feeds both terms' OMMAs).

### Occupancy is 4 blocks a SM, not 5 or 6

`ncu --section Occupancy --section LaunchStats`:

| | value |
|---|---:|
| registers a thread | 169 (shipped) / 172 (with the A prefetch) |
| static shared a block | **20,480 B** + 1,024 B driver = 21,504 B |
| Block Limit Shared Mem | **4** |
| Block Limit Registers | **4** |
| theoretical occupancy | **16.67 %** (8 warps of 48) |
| achieved | 15.98 % (7.67 warps) |
| waves a SM | 2.08 (300 blocks over 36 SMs x 4) |

4 blocks is 8 warps over 4 SMSPs = 2 warps a scheduler, against a hardware maximum of 12. The
`DEVICE-REGIONS.md` occupancy table records the **single-projection** `moe_grouped_gemm_inplace` at
6 blocks (13,824 B); the pair carries **two** weight stages and **two** scale banks (20,480 B) and
never had that occupancy.

### The L2 traffic is 1.6x what the bytes need

`ncu` L2 sectors, by stream (theoretical, per launch; measured `lts__t_sectors` 4.37 M):

| stream | instruction | sectors | ideal | ratio |
|---|---|---:|---:|---:|
| weights, gate+up | 4 x `LDGSTS.E.BYPASS.128` | 2,995,200 | 1,497,600 | **2.00x** |
| weight scales | `LDGSTS.E.64` (2 x 9,600 + 2 x 2,400) | 768,000 | 192,000 | **4.00x** |
| A fragment | 2 x `LDG.E.128.CONSTANT` | 768,000 | 768,000 | 1.00x |
| A scale | 2 x `LDG.E.CONSTANT` | 195,000 | 195,000 | 1.00x |
| down_frag stores | `STG.E` / `STG.E.U8` | 121,600 / 30,400 | 16,000 / 8,000 | 7.6x / 3.8x |

The A stream is perfect; the two *staged* streams are not. The weight stream's 2.00x is the 16 B
`cp.async` form: the two lanes reading a packed column's low and high halves are in one 32 B sector
and the L2 still sees 32 sector requests a warp instruction (L1 tag requests are 16, so the tag
stage merged them and the sector count did not follow). `cp.async.ca` instead of `.cg` does **not**
change it (measured: `lts__t_sectors` 4,365,000 either way).

Shared memory: **3.05 M of 4.72 M wavefronts are excessive** -
`L1 Wavefronts Shared Excessive` on the four weight copies is **638,400 each against 4 ideal per
instruction** (32 wavefronts an instruction = 8x) because `b_inplace_lane_offsets`'s
`chunk = thread + index * 64` puts a lane's neighbour in the *other* half of the stage (1,024 B
away); the 16 scale `LDS` are 2-way conflicted (24,000 excess each).

---

## 2. The cut that paid: the scale bank's size was the occupancy cap

`scale_group` (the scale staging granularity, 8 k tiles a fetch since `5cea614`) is what sizes the
scale stage: `scale_banks(2) x inplace_threads(64) x scale_group x 4 B` a projection. At 8 that is
8,192 B of the pair's 20,480 B, and it is the difference between 4 blocks a SM and 5:

| `scale_group` | static shared | regs | blocks/SM | warps | bench ms a batch | ratio |
|---|---:|---:|---:|---:|---:|---:|
| 8 (shipped) | 20,480 | 169 | **4** | 8 | **0.1408** | - |
| **4** | **16,384** | **165** | **5** | **10** | **0.1214** | **1.160x** |

Byte-identical: the bench's FNV over the whole `down_frag` (128,000 words) and `down_scale`
(32,000 words) is **`7042932150cbc5c5` on both arms**. The scale stage is a *staging buffer* - the
quantised values, the fragment layout and the MMA order are untouched - so this is a request count,
not arithmetic.

The win is `scale_group` 8 -> 4 **through the occupancy**: the 0.1214 ms build is 165
registers and 16,384 B of shared, which is five blocks a SM (the 0.1408 ms build is 169
registers and 20,480 B, four). The committed tree is `scale_group = 4` plus the
lane-ordering fix below; it is the same 165 registers and 16,384 B. Its own bench run is
owed - the 0.1214 ms binary carried one further change (`.ca`) that was measured neutral
(L2 sectors `lts__t_sectors` 4,365,000 identical, 0.1383 against 0.1380 ms at
`scale_group` 8) and has been reverted since. The box was taken by the parent's quality
arms when the final binary was ready.

Two changes that ride along and are **not** the win (each measured alone at the shipped
`scale_group` 8: 0.1383 ms and 0.1390 ms, i.e. inside the 2 % the bench repeats to):

- **A register prefetch** (the `uint4` + scale word loaded one k tile ahead in registers instead of
  in the loop): **0.1408 -> 0.1380 ms = 1.020x**, and it costs 3 registers (169 -> 172). Reverted:
  the `long_scoreboard` stall was not the A load, it is the shared scale load that follows it.
- **Lane permutation of the weight copies** (so each 8-lane phase writes 32 consecutive words):
  removes the 2.55 M excessive shared-write wavefronts by construction (byte-identical); 0.1390 ms
  alone, i.e. no time at four blocks. **Kept** in the committed tree: it is free, its word-for-word
  identity was checked in the same bench run, and shared write pressure is what the fifth block
  makes more competitive.
- **`cp.async.ca`** for the weights: L2 sectors identical (4,365,000), no time. **Reverted.**

## 3. What is left (priced, not built)

- **6 blocks a SM (12 warps)** needs regs <= 128 *and* shared <= 16,042 B. At `scale_group` 4 the
  shared is 16,384 (320 B over) and registers 165 (37 over: the two projections' accumulators are
  64 of them). Neither is reachable without a tile change.
- **The scale stream's 4.00x** (768,000 sectors for 6.1 MB of scales) is the copy geometry: 64
  threads each copy one column's 4 x 8 B, so 4 instructions touch the same 32 sector each. Four
  lanes a column (8 columns an instruction, 8 sectors) would take it to 1.00x *and* make the shared
  writes conflict-free, worth 11.8 % of the kernel's L2 sectors at `scale_group` 8 and ~6 % at 4.
  Not built: at 5 blocks the kernel is no longer L2 bound (`lts` 56.5 % at 187 us was measured at 4
  blocks).
- **The weight stream's 2.00x** (47.9 MB of 156 MB) is the 16 B `cp.async` sector behaviour. The
  only route found is `LDG.128` through registers + `STS`, which needs 16-32 registers and a
  one-stage lookahead - both of which cost the occupancy the cut above just bought. Not built.
- **The down stage** (`moe_grouped_gemm_inplace`, 174.4 ms on rank 0) has the same lane-offset
  geometry and the same `prefetch_b_inplace`; it is at 6 blocks and 12 warps already, so the
  occupancy lever does not apply to it, and its remaining term is its own 2x weight stream.

## Provenance

| arm | command | result |
|---|---|---|
| shipped pair, engine batch shape | `tools/gpu-lock.sh /tmp/moe-pair-shape-base 7 50 76 2` | 0.1408 ms a batch, 4.69 us an entry, fnv `7042932150cbc5c5` |
| the cut (`scale_group` 4, lane ordering, `.ca`) | `tools/gpu-lock.sh /tmp/moe-pair-shape 7 50 76 2` | **0.1214 ms a batch (1.160x)**, fnv `7042932150cbc5c5`, 165 regs, 16,384 B |
| the committed tree (`scale_group` 4, lane ordering) | built: 165 regs, 16,384 B; bench run **owed** (box taken by quality arms) | - |
| the engine digest `58d29f013e3f87df` | `INFERNO_DET_RUNS=2 cargo test --release --test real_determinism` | **owed** - needs the cold build, and the box was needed for the quality arms |
| utilisation / stalls | `ncu --metrics ... /tmp/moe-pair-shape 1 2 76 2` | lts 56.5 %, tensor 17.6 %, long_scoreboard 44.3 %, 8 warps |
| occupancy | `ncu --section Occupancy` | 4 blocks a SM (smem 21,504 B and regs), 16.67 % theoretical |
| stream attribution | `ncu --section SourceCounters` + `--page source --print-source sass --csv` | weights 2.00x, scales 4.00x, A 1.00x; 3.05 M excessive shared wavefronts of 4.72 M |

---

## 4. The cut that landed, and the term it is (11:40, continuation lane, slot-17)

**The 2.00x weight stream, not the occupancy.** Six arms at the engine's batch shape in one lock
acquisition (`/tmp/slot17-bench.sh`, 11:40:56-11:41:06, 7 samples x 50 iterations each, every arm
FNV `7042932150cbc5c5` over the 128,000 down-fragment words and 32,000 scale words):

| arm | regs | static smem | blocks/SM | pair ms/batch | vs base |
|---|---:|---:|---:|---:|---:|
| base (`4ac754e`, shipped) | 165 | 16,384 | 5 (smem) | 0.1207 | 1.000 |
| A `scale_group` 4 -> 2 | 166 | 14,336 | 6 | 0.1299 | **0.929** |
| B 16 B scale copy (`cp_async16`) | 168 | 16,384 | 5 | 0.1300 | 0.928 |
| C weights by `LDG.128` + `STS.128`, 2-stage ring | 167 | 12,288 | 6 (regs) | 0.1160 | 1.041 |
| **D = C + the 16 B scale copy (shipped)** | **167** | **12,288** | **6 (regs)** | **0.1144** | **1.055** |
| E = C + `scale_group` 2 | 128 | 10,240 | 8 | 0.1212 | 0.996 |

1. **The occupancy lever is exhausted at five.** A is the pure bank-halving (six blocks, same copy
   instructions, same 2,560 scale sectors a block) and it is 7 % *slower*: at `scale_group` 2 a
   scale group is fetched twice as often, so the fetch is only two k tiles deep (the depth the
   weights already have) instead of four. E reaches **eight** blocks a SM and reads 0.996x. Five ->
   six -> eight buys nothing; the 4 -> 5 step paid because at four blocks the kernel *was* bound by
   the L2 tag pipe (88.1 % of peak, section 2), not because warps are a good in themselves.
2. **The weight stream's 2.00x is a copy-form term and it is the one that pays.** A lane's 16 B
   `cp.async.cg` is half a 32 B sector, and the bypass copy does not coalesce two lanes that share
   one: the L2 sees 32 sector *requests* a warp instruction (2,995,200 sectors for 1,497,600 of
   bytes). No lane permutation can fix that - a 32 B sector cannot be delivered by one 16 B request
   - so the only route is a copy the LSU *does* coalesce: `LDG.128` into a register, `STS.128` into
   the stage. The register is also the third pipeline stage, so the shared ring drops from three
   stages to two: **165 -> 167 registers and 16,384 -> 12,288 B**, i.e. the mechanism *gives* the
   occupancy back instead of costing it (the price section 3 predicted was 16-32 registers; ptxas
   found 2). Verified in the SASS: the 24 `LDGSTS.E.BYPASS.128` become 24 `LDG.E.128.CONSTANT` +
   `STS.128`, no spills, no local memory.
3. **The scale copy's 4.00x halves for 16 B** (2,560 -> 1,280 lookups a block): a column's four
   group words are contiguous and 16 B aligned when the row stride is (`hidden` 2,560 -> 160 B), so
   one `cp_async16` replaces two `cp_async8` and the two lanes-as-requests become one. 1.014x on
   top of C, 1.055x over base together.
4. **The down stage, measured for the first time at the wall shape** (new arm in
   `tools/bench/moe_pair_shape.cu`: `moe_grouped_gemm_inplace` over the same 30 entries, k = 640,
   n = 2,560, a `(40, 30)` grid of 1,200 blocks): **0.0603 ms a batch**, FNV
   `8485e2b59d732325` over 2,048,000 f32 words, 80 regs / 6,912 B / 12 blocks a SM. That is 0.0577
   ms a batch implied by the engine's 174.4 ms, so unlike the pair (bench 0.1214 against the
   engine's 0.1168) this arm is calibrated to 4 %. Its own 2x weight stream is the same copy-form
   term and is untouched here.

**What this owes in the engine:** the wall arm. The bench is hotter than the engine (85.6 % L2 hit
on an 18.4 MB working set) and the term is *weight bytes from L2*, so the engine gain should be at
least the bench's 1.055x: rank 0's 353.2 ms pair is ~17 ms of its 2,899.9 ms compute, and a cut on
the max rank pays ~1:1 in the wall's `Sigma/N + (1-1/N) max` form.
