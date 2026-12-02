# I-075 — is the NVFP4 expert fragment repack necessary at all?

**Lane:** analysis only. No kernel change, no `exec.zig` forward change. The reverted I-074 stage-B1 tree was used as
a reference and read, not finished. Measurements quoted are the ones already on the record
(`3ba8571` merge message and the stage-A report); every number I *derive* from them is labelled "model".

## Verdict, first

**(a) is right: the block-scaled MMA can read the checkpoint's own NVFP4 bytes in place, and the permutation is
purely an address computation done at `ld.shared` time.**

Concretely, from our own code:

1. `b_frag` is **not** a DRAM requirement. Both FP4 GEMM kernels already stage `b_frag` through shared memory with
   `cp.async` and read the operand with `ld.shared` before `OMMA.SF`. Nothing consumes B straight from global.
2. The permutation is a **permutation of 4-byte words inside one (64-k × 8-n) tile**, bijective, with **no
   cross-tile dependence**. Both directions are closed-form functions of `(n, k_tile, quad, r)`.
3. Our 12-tensor slab is already addressed this way: the tier's `slab` provider hands the forward
   `RoutedSlab{gate, up, down}` as **per-expert base pointers** derived from `shard.slabRecords` offsets, and the
   decode GEMV reads them in place today. That is exactly basalt's "a pointer per expert, no gather".
4. The in-kernel staging cost is **zero new shared memory and zero new copy instructions** — not "small", zero —
   because the same 2048 B per (block, k-tile) are already staged; only the smem *destination* word and the two
   *source* byte offsets change. There is a bonus: the in-place read of the operand is conflict-free by
   construction (`b0 = b_words[n_tile*32 + lane]`).

Therefore **the repack is not necessary, the fragment slots are not necessary, decode and `fillTierSlab` need not be
touched**, and I-074 stage B1's premise ("a tier slot holds ONE layout") is refuted. I-074 B1 should stay reverted.

What this does **not** do: it does not by itself make prefill faster. The MMA is still not wired into
`routedExpertSlabRows` (stage B2). But (a) makes B2 *smaller* than the plan thought, because it deletes the slot
work, the fragment decode GEMV and the repack counter from B2's prerequisites.

---

## Q1 — What does `launchNvfp4Mma` actually require?

`core/src/hw/gemm.zig:242` requires exactly four device buffers and a shape:

- `a_frag`, `a_scales` — activation fragments, written by `quantize_activations_nvfp4`.
- `b_frag`, `b_scales` — weight fragments. The only assertions are `assert(b_frag.bytes > 0)` and
  `assert(c.bytes > 0)` (`gemm.zig:253-254`); the sizes come from `weightFragmentWords` / `weightScaleWords`,
  which are `k_tiles * n_tiles * 64` words and `k_tiles * n_tiles * 8` words — **the same byte counts as the
  checkpoint's packed weights and scales**, i.e. the repack is length-preserving.
- `Shape.validate` requires `m ∈ [1, 8192]`, `n % 64 == 0`, `k % 64 == 0` (`gemm.zig:89-105`). Real shapes:
  gate/up `n=640, k=2560`, down `n=2560, k=640` — all satisfied with no padding.

**So `b_frag` is a DRAM pointer to a byte buffer, nothing more. The layout contract is entirely about what the kernel
*computes* from the bytes, not about what the caller must pre-arrange.** The load path, quoted:

`core/src/kernels/gemm.cu:412-426` (dense) — the whole of the B side's global access:

```cpp
__device__ __forceinline__ void nvfp4_prefetch_b(uint32_t *dst, uint32_t *dst_scale,
                                                const uint32_t *src_frag,
                                                const uint32_t *src_scale,
                                                int k_tile, int n_tile0, int n_tiles) {
    const int64_t frag_base = (static_cast<int64_t>(k_tile) * n_tiles + n_tile0) * nvfp4_b_words_per_tile;
    cp_async16(&dst[threadIdx.x * 4], &src_frag[frag_base + threadIdx.x * 4]);
    if (threadIdx.x < nvfp4_b_scale_stage_words) {
        const int64_t scale_base = (static_cast<int64_t>(k_tile) * n_tiles + n_tile0) * nvfp4_b_scale_words_per_tile;
        cp_async4(&dst_scale[threadIdx.x], &src_scale[scale_base + threadIdx.x]);
    }
}
```

and the consumption, `gemm.cu:436` + `gemm.cu:492-497`:

```cpp
__shared__ uint32_t b_stage[stages][nvfp4_b_stage_words];      // 3 x 2048 B, cp.async pipeline
...
const uint32_t b0 = b_words[(n_tile * warp_size + lane) * omma_b_words];
const uint32_t b1 = b_words[(n_tile * warp_size + lane) * omma_b_words + 1];
const uint32_t scale_b = b_scales[n_tile * omma_n + lane / 4];
omma_nvfp4(acc[n_tile], a, b0, b1, scale_a, scale_b);
```

with `b_words = &b_stage[k_tile % stages][0]` (`gemm.cu:479`). The grouped kernel is the same protocol
(`moe.cu:775-790` `prefetch_b`, `moe.cu:802` `__shared__ b_stage[stages][b_stage_words]`, `moe.cu:863-870`).

**Answer: `b_frag` is copied to shared memory before any `OMMA.SF` touches it. Only one `cp.async16` per 16 B chunk and
two `ld.shared` per MMA are involved. There is no "the weights must already be in fragment order in DRAM" requirement
anywhere in the ISA-facing code; that requirement is created solely by the *index expressions* `frag_base + chunk*4`
and `(n_tile*warp_size + lane)*2`.** The file header of `gemm.cu:17-21` even says so out loud — "every lane loads its
own fragment words with plain `ld` **from buffers already arranged in fragment order**". The arrangement is a
convenience chosen by `pack_nvfp4.zig`, not a constraint of the instruction.

## Q2 — What is the permutation, concretely, and is it per-tile?

From `pack_nvfp4.zig:154-191` (`packWeightTile`), the single definition — addresses shown in bytes, the unit the
checkpoint's `[N, K/2]` nibble rows are walked in:

```
tile      T = k_tile_index * (n/8) + n_tile_index
lane      l = 4 * (n % 8) + q            with quad q = l % 4
word      r ∈ {0,1}
fragment word index  = T*64 + l*2 + r
packed byte offset   = n*(K/2) + k_tile_index*32 + 4*q + 16*r
```

(`k_start = k_tile_index*64 + 8q + 32r`, then the source byte is `column*(K/2) + k_start/2`, `pack_nvfp4.zig:176-177`.)
Inverting, for a checkpoint-layout word at `n*(K/2) + o` with `o ∈ [0,32)` inside its k-tile's 32-byte segment:

```
q  = (o % 16) / 4        r = o / 16
l  = 4 * (n % 8) + q
frag_word(n, k_t, q, r) = (k_t*(N/8) + n/8) * 64 + l*2 + r
```

**Three structural facts, each of which is what the verdict rests on:**

1. It is a permutation of **4-byte words**, not of nibbles or bytes. `k_start = k_t*64 + 8q + 32r` is always a
   multiple of 8, so `k_start/2` is a multiple of 4 (`pack_nvfp4.zig:176-177`, `readWord`). No byte surgery, no
   nibble shifting — which is why the whole thing can be expressed as an address.
2. It is **bijective inside one (64-k × 8-n) tile**. The 64 fragment words of tile `T` are exactly the 8 columns'
   32-byte k-segments for k-tile `k_t`, and every one of those 256 packed bytes appears once.
   `pack_nvfp4.zig`'s round-trip test is the standing proof; `weightBuffers` shows
   `packed_bytes == fragment_bytes` exactly.
3. It has **no cross-tile dependence**. The map above is a closed form in `(n, k_t, q, r)`; neither direction needs
   data from another tile, another column, or another k step. There is no transpose, no reduction, no shuffle
   between lanes.

So the answer to the question as posed — "if that map is an address computation, in-kernel staging is possible" — is
**yes, and it is a *pure* address computation: it decomposes into `column → base address` and `(q, r) → offset within
one 32-byte segment`.**

The same holds for scales (`pack_nvfp4.zig:183-189`): fragment scale word `T*8 + n_local` is the 4 bytes at
`n*(K/16) + k_t*4`. A 4-byte-granular copy, which the kernel already does with `cp_async4`.

## Q3 — Can our 12-tensor slab be read in place?

**Yes, and we already do it in production — for decode.** `core/src/model/loaded.zig:4096-4135` (`TierProvider.slab`)
resolves one expert to a slot base and then to two in-slab extents per projection:

```zig
const base = self.tier.slotBuffer(slot);
const meta = index.meta(layer, expert);          // shard.slabRecords, computed once
.gate = try packedMatrix(base, meta.extent(0), meta.extent(1), inter, hidden, meta.scales[0]),
```

and `packedMatrix` (`loaded.zig:3499-3531`) builds the view as `base.pointer + weight.offset` /
`base.pointer + scales.offset`, asserting `offset % shard.alignment_bytes == 0` (`alignment_bytes = 16`,
`shard.zig:145`). The extents are `shard.slabRecords`' twelve records (`shard.zig:798-880`), in walk order
`{weight, weight_scale, weight_scale_2, input_scale} × {gate, up, down}` at fixed offsets:

| record | offset | bytes |
|---|---:|---:|
| gate weight | 0 | 819,200 |
| gate weight_scale | 819,200 | 102,400 |
| up weight | 921,632 | 819,200 |
| up weight_scale | 1,740,832 | 102,400 |
| down weight | 1,843,264 | 819,200 |
| down weight_scale | 2,662,464 | 102,400 |

(the six scalar `weight_scale_2`/`input_scale` records account for the remaining 84 B of the 2,764,884 B image inside
the 2,768,896 B stride; the six NVFP4 records are the 2,764,800 B the repack moves.)

**So the in-place path needs exactly what basalt has: one base pointer per expert, plus constants.** Ours are even
simpler than basalt's `blk_off`/`tile_off` because the offsets are *uniform across experts of a layer* — they come from
the manifest's shapes, not from a per-blob layout — so there is nothing to plan on the device:

```
gate_weight_ptr[expert]  = slab_base[expert] + 0
gate_scale_ptr[expert]   = slab_base[expert] + 819,200            (and the same two per projection)
```

with `slab_base[expert]` being what `provider.slab` already returns to `exec.zig` at
`exec.zig:4131` (`const slab = try provider.slab(provider.user, layer, expert)`). A grouped launch therefore needs one
device table of per-expert base pointers (8 B × distinct experts, ≤ 512 = 4 KB per projection) in place of today's
single `b_frag` pointer plus the `expert * k_tiles * n_tiles * 64` stride (`moe.cu:817-820`). `tile_expert[]` already
exists, so the block already knows which expert it owns; it needs one extra `ld.global` for the base.

The 12-tensor split is therefore **not** an obstacle: it is one indirection, exactly the indirection the GEMV path
already performs 24,571 times per chunk.

## Q4 — What does the in-kernel staging cost?

**Zero bytes and zero extra copy instructions, with one alignment constraint.** The reason is that the fragment layout
and the checkpoint layout hold the same 2048 B per (64-column block, 64-deep k step), and the checkpoint's 2048 B
decompose into exactly the same 128 × 16-byte chunks — just gathered from 64 segments instead of one run.

The recipe, derived from the map in Q2. For one n-tile's 8 columns and one k-tile, a column's 32 packed bytes are 8
words: bytes 0..15 are `q = 0..3, r = 0` and bytes 16..31 are `q = 0..3, r = 1`. So lay shared memory out as two
32-word-per-n-tile halves of the *packed bytes verbatim*:

```
S0[4*c + q] = packed word at (column c, k_tile, q, r=0)      // bytes 0..15 of the segment, contiguous
S1[4*c + q] = packed word at (column c, k_tile, q, r=1)      // bytes 16..31, contiguous
```

The stage copy becomes (128 threads, 4 chunks each, in `moe.cu`'s grouped kernel; identical shape in `gemm.cu`):

```cpp
const int chunk = lane + index * warp_size;      // 0..127
const int c    = chunk / 2;                      // 0..63, column within the 64-column block
const int half = chunk % 2;                      // 0 -> S0, 1 -> S1
const int64_t src = weight_ptr /*per expert*/
                  + (int64_t)(n_tile0 * omma_n + c) * (k_cols / 2)   // packed row stride
                  + k_tile * 32 + half * 16;
cp_async16(&dst[half * 256 + c * 4], (const void *)src);            // 16 B contiguous, both sides
```

and the operand read becomes **one `ld.shared` per word**:

```cpp
const uint32_t b0 = b_words[                        n_tile * warp_size + lane];
const uint32_t b1 = b_words[omma_n_tiles * warp_size + n_tile * warp_size + lane];
```

because `4*c + q` with `c = n_tile*8 + lane/4, q = lane%4` is `n_tile*32 + lane` exactly.

**Quantified:**

| item | today (fragment DRAM) | in place (checkpoint DRAM) |
|---|---|---|
| shared memory per stage | 512 words = 2048 B (+ 256 B scales) | **identical** |
| `cp.async` per (block, k-tile) | 4 × cp.async16 + 2 × cp.async4 per lane | **identical instruction count** |
| global read shape per (block, k-tile) | one contiguous 2048 B | 64 × 32 B at stride `K/2` (1280 B or 320 B) |
| `ld.shared` per MMA | 2 × 32-bit | 2 × 32-bit |
| bank behaviour of `b0` | words `2*lane` → stride 2 (vectorises to one `ld.shared.v2`, or 2-way) | words `lane` → **conflict-free by construction** |
| address arithmetic | ~3 IMAD per chunk | ~5 IMAD per chunk (both strength-reduce; `k_tile*32` is an induction, `n*(K/2)` is per-chunk invariant) |
| extra per block | — | one `ld.global` for the expert's base pointer |

Two things worth stating rather than implying:

- **The sector count does not change.** A 16-byte request lands inside one 32-byte L2 sector and its partner thread
  consumes the other half of the same sector; per (block, k-tile) the in-place read is 64 fully-used 32-B sectors and
  the fragment read is 16 × 128 B lines. Byte-for-byte the same traffic — same as basalt reading `blob[j] + w_off` at
  `kBRowBytes = 72`. What differs is DRAM **row locality**: basalt reads 128 B per column per k-tile and we would read
  32 B, four times more scattered within an 80 KB window. That is the one real performance risk, and it is the thing
  the measurement in §"the one measurement" exists to catch. If it bites, the fix is a staging-depth change
  (two or four k-tiles per stage → 64 or 128 contiguous bytes per column), not a layout change.
- **The alignment constraint is real but satisfied exactly.** `cp.async16` needs a 16-byte-aligned global address, so
  the packed row stride `K/2` must be a multiple of 16, i.e. **`K % 32 == 0`**, and the scale stride must satisfy
  **`K % 64 == 0`** for 4-byte scale copies. Real shapes: 2560 and 640 — both fine. A future shape that is not would
  need the 4-byte `cp.async4` fallback (4 instructions per 16 B) or 8-byte splits. This must be an assert, not an
  assumption.

So: the kernel **already has the smem staging**; only the address computation changes. This is the small-change case,
not the large one.

## Q5 — The three options, priced on one 448-token prefill chunk

Baselines on the record: repack **0.49 ms/fill** (2.753 s / 5,613 fills); prefill fetch 1.389 → 2.806 s;
decode fetch 0.378 → 1.049 s; extrapolation **~12 s per 448-token chunk**; MMA **96.6 TFLOPS** at M=448 vs the GEMV
family's **0.73**; MMA at M=16/N=10240 **35.09 TFLOPS**.

Per-chunk fill count (model, not measured): at 448 tokens × top-10 = 4,480 pairs over 512 experts, the expected number
of distinct experts is `512·(1 − (1 − 1/512)^4480) ≈ 511.9`, so **48 × 511.9 ≈ 24,571 fills per chunk**, i.e. **67.9 GB**
of expert weight bytes — the whole 67.95 GB expert set, read once. This reproduces the recorded ~12 s
(`24,571 × 0.49 ms = 12.04 s`), so the two numbers corroborate each other.

| | bytes moved per chunk | ms per chunk | decode | `fillTierSlab` | slot layout |
|---|---|---:|---|---|---|
| **(a) in place, swizzle in smem** | **0 extra** (the 67.9 GB fetch is already there) | **0** in the fill; kernel-side ≈ 0, to be confirmed | **untouched** (GEMV on checkpoint layout) | **untouched** | unchanged |
| **(b) fused permute into the assembly copy** | still permutes 67.9 GB on the host; saves one cache-hot 2.76 MB re-read per fill | **7.4 – 11 s** (est. 0.30–0.45 ms/fill) | must change (fragment GEMV) | rewritten | fragment |
| **(c) host repack at fill (reverted, measured)** | permutes 67.9 GB on the host after the copy | **12.0 s** (measured 0.49 ms/fill) | must change | rewritten | fragment |
| (d) *same design, permute on the GPU instead* | +2 × 2.76 MB HBM per fill = **+136 GB** HBM per chunk | **~0.3 s** (+ 24,571 launches) | must change | rewritten | fragment |

Option (d) is included because the reverted commit proposed it as the fix ("a GPU permute kernel … ~7 us should remove
essentially all of it"). It does — from 12 s to ~0.3 s — but it is still 0.3 s of pure overhead plus a launch per fill,
against (a)'s zero, and it keeps the fragment decode GEMV and the repack counter. **If (a) works, (d) is not worth
building.**

Note what the table says about the *shape* of the mistake: the cost was never the bytes (the repack writes the same
2.76 MB the fill was already moving). It was that the work happened **per fill** on the host. Basalt pays the
equivalent permutation **per tile inside the kernel**, once per read, and gets it almost free because the tile is in
registers/shared memory anyway. We were paying it per fill at 5.6 GB/s of host throughput.

## The exact code sites for (a)

| file | function / line | change |
|---|---|---|
| `core/src/kernels/moe.cu` | `prefetch_b` (775-790) | `const uint32_t *src_frag` → `const void *w_base` + `const void *s_base`; the 4-chunk loop computes `c`/`half` and the two offsets as in Q4; scale source offset becomes `n*(k_cols/16) + k_tile*4` |
| `core/src/kernels/moe.cu` | `moe_grouped_gemm` (794-880) | one extra `const int64_t *__restrict__ expert_weight` / `..._scale` argument; drop `frag_expert_base`/`scale_expert_base` (817-820), look up the block's expert instead; two index expressions at 863-866 |
| `core/src/kernels/moe.zig` | `launchGroupedGemm` (663-716) | two extra `*const cuda_context.DeviceBuffer` arguments + the asserts (`k_cols % 32 == 0` for the 16 B stage, `k_cols % 64 == 0` for the scales) |
| `core/src/model/exec.zig` | `moeRoutedSlab` (3947-3992) / `routedExpertSlabRows` (4106-…) | fetch `slab` for each expert of the batch *before* the launch, write the six base pointers into a per-layer table, upload it once per batch; launch the grouped GEMM instead of three GEMVs |
| `core/src/model/loaded.zig` | `packedMatrix` (3499-3531), `TierProvider.slab` (4096-4135) | **none** — it already serves exactly the base pointers needed |
| `core/src/hw/gemm.zig` | `launchNvfp4Mma` (242) | **none** — the dense kernel is out of scope; a dense in-place variant would be the same recipe if ever needed |

**Size of change: 3 files that must change (`moe.cu`, `moe.zig`, `exec.zig`), 6 functions, ≈ 170–220 lines net** —
about half of it the new test. Zero new shared memory, zero new device buffers beyond a ≤ 4 KB pointer table per
projection, no change to the tier, the placement planner, the GEMV family, `fillTierSlab`, or decode.

Evidence that this is the small change and not a rewrite: `hw/gemm_peak.zig` already allocates **both** `w_packed` and
`w_frag` for the same matrix, and `kernels/moe.zig`'s real-shape test (`4304`) already uploads experts and runs the
grouped GEMM end to end. Both harnesses are one layout switch away from the A/B.

## The one measurement that would prove or kill it cheapest

**A/B `moe_grouped_gemm` over one synthetic expert at the real prefill tile shape, fragment order versus checkpoint
order in place, asserting bit-identical output and comparing TFLOPS.**

- Where: a new test in `core/src/kernels/moe.zig`, beside the real-shape test at `4304`, reusing `HostExpert`,
  `ExpertWeights` and `Stage`. Add packed-order weight buffers (`host.quantized.gate_up` bytes uploaded directly —
  819,200 B, the same bytes `packWeights` consumes) beside the existing fragment buffers.
- Shape: **one warp, 16 rows, `n_cols = 640`, `k_cols = 2560`, 40 k-tiles** — the production grouped tile at
  M ≈ 8.75 padded to 16, not the 448-row dense shape.
- Pass criteria: (i) every f32 output word identical — achievable because both sides run the same `OMMA.SF` over the
  same bytes in the same order, so this is a bit-identity, not a tolerance; (ii) TFLOPS within ±3 %.
- Cost: ~60 lines, seconds of GPU time on one idle card, no tier, no model, no forward, no checkpoint.

It is decisive because it isolates the only two things that can differ: **correctness** (the address map — provable by
bit-identity) and **the one performance risk** (32 B strided column reads instead of a 2048 B contiguous run). If both
hold, in-place is free and (a) is proven; if (i) fails, my map is wrong; if (ii) fails, the fallback is a deeper stage
(two k-tiles per `cp.async` group), not a layout change.

Cheaper prerequisite, at zero GPU cost: a pure-Zig test asserting that the in-place map reproduces `packWeights`'
placement for every `(tile, lane, word)` of a 2-tile matrix, before any CUDA is touched. Minutes, and it eliminates
an off-by-one from being diagnosed on the GPU.

## What this retires, and what it does not

- **Retires:** the premise of I-074 stage B1. `pack_nvfp4.packWeights` has no production consumer on `HEAD` — its only
  callers are the `gemm.zig` and `moe.zig` test harnesses (`gemm.zig:609,1620,2075`, `moe.zig:1903,1911`), plus the
  reverted `repackSlabImage` (`loaded.zig:3633` in the working tree only). Making the MMA read in place leaves it as a
  test fixture, which is fine.
- **Does not retire:** I-074 stage B2. The MMA still has to be launched from `routedExpertSlabRows` for the win to be
  real, and at the real per-expert M the measured 35.09 TFLOPS (18.3 % of peak) — not the 96.6 at M=448 — is the
  number to beat. (a) removes B2's prerequisites; it does not deliver B2.
- **One design point B2 must settle, flagged not decided:** `prepare` keeps only `capacity` = 10 experts resident
  (`exec.zig:3336`, `loaded.zig:4144`), so the grouped launch is per batch of ≤ 10 experts ≈ 10 row tiles, i.e.
  ~2,500 launches per chunk rather than basalt's one FLAT launch per layer. That is a 10× reduction on today's 24,571,
  but it is not their design; the tier's pool size is the binding constraint.
