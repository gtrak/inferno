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
