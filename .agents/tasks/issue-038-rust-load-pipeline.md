# I-038 — the weight-loading pipeline moves to Rust

**Depends on I-036.** Can run in parallel with I-037 once the handle ABI is stable.

## Why

Loading is bulk, once, and dominated by `mmap` lifetimes and slice indexing into mappings — the same
self-referential hazard `Model.init` just hit (a dangling interior pointer caught only at runtime).
Rust handles it structurally by owning the mapping and indexing by offset.

## Scope — the pipeline only, two deliberate carve-outs

Moves to Rust:

- Mapping lifetimes: open, hold, and drop the 11 safetensors shards; nothing may outlive its mapping.
- Load ordering and pacing: which tensors go first, how H2D streaming is paced against the 6.7 GiB/s
  per-GPU PCIe measurement (cold 4-stream 4.56–6.11 GiB/s).
- Per-rank capacity negotiation against **measured** free VRAM, and the resulting VRAM/host split.
- Read-back verification of loaded extents (already implemented in Zig by I-017a; it moves with the
  pipeline because it is part of "prove the bytes landed").

**Stays in Zig** (both are bug-class guards, not language preference):

1. **`mem/placement.zig`'s layout algebra.** `kernels/moe.zig` and `model/multi.zig` import it, so its
   sizing formulas are part of the kernels' contract. Bug class #1 (1.4 MB written past a 64 KB buffer)
   was two sizing formulas drifting between modules; moving this across a language boundary creates the
   worst version of that bug. Expose the placement **decision as data** over the ABI instead.
2. **Zig keeps only a *fixture-grade* reader.** The production parser moves to Rust with the pipeline,
   because loading is integration work and this is now explicit: Zig infers, Rust integrates. The Zig
   reader that remains serves the tiny fixture (`model/load.zig`) and the quantisation goldens
   (`weights/quant.zig`) — a **different artifact** from the 132 GB checkpoint, so this is a split by
   artifact rather than two parsers doing the same job.
   - The production parser's refusal tests move with it, translated: overlapping offsets, trailing bytes,
     header length past EOF, shape contradicting byte length, unsupported dtype, rank-six shape, and a
     partially-downloaded shard that must still present a complete header. Those are the modes that
     corrupt a load *silently*; they are the point, not an afterthought.
   - Anything the Zig side must still parse (the fixture) keeps its own small refusals. Where both
     implementations can see the same input, prefer **shared conformance vectors** — one set of
     malformed headers both must reject — over a hand-written second suite.
   - `kernels/ple.zig` reads the real 47.7 GiB n-gram table in a test; that stays a Zig test reading
     through the fixture-grade reader, and is not a reason to keep the production parser here.

**Stays in Zig** (this one is a contract, not a convention):

1. **`mem/placement.zig`'s layout algebra.** `kernels/moe.zig` and `model/multi.zig` import it, so its
   sizing formulas are part of the kernels' contract. Bug class #1 (1.4 MB written past a 64 KB buffer)
   was two sizing formulas drifting between modules; moving this across a language boundary creates the
   worst version of that bug. Expose the placement **decision as data** over the ABI: Rust decides
   *what* to load and *where it goes*, Zig answers *how big and with what stride*.

## The cross-ABI shape (decided 2026-11-25, so pass 1b matches pass 1a)

Rust owns the mapping, the parse and every decision; **Zig executes the copy**, because CUDA symbols are
confined to `core/src/{hw,bench}/` by invariant. So the bytes cross as a borrowed pointer plus a descriptor,
never as an owned buffer:

```c
inferno_load* inferno_load_open(u32 device_index);          /* context, arena, measured free VRAM */
int32_t inferno_load_extents(inferno_load*, const Extent*, u32 count, const uint8_t* base);
int32_t inferno_load_witness(inferno_load*, u64 dst_offset, u64 len, u64* out);
void    inferno_load_close(inferno_load*);
/* Extent { u64 src_offset, u64 dst_offset, u64 len } relative to `base`. */
```

Rules that make this safe rather than merely working:

- **`base` is borrowed for the call only.** Zig must never retain it: the copy is synchronous, so the
  contract is enforceable on the Rust side by passing `&[u8]` (a borrow that cannot outlive the call) and on
  the Zig side by asserting non-null, `len > 0`, and a sane upper bound. No pointer is stored in the session.
- **Coarse, not chatty.** One call covers an array of extents (~43,738 per rank today), and Zig loops
  internally in 64 MiB chunks (`shard.zig: read_chunk_bytes`). Per-extent calls would be ~20 ns of ABI each,
  but a descriptor array keeps the boundary honest about who decides what.
- **Verification stays a decision.** Zig returns a witness (FNV over the D2H read-back); Rust compares it
  against the hash of its own mapped bytes. The bytes never come back to Rust to be re-checked by hand.
- **Pageable and synchronous, for now.** Rust's mapping is page-cache backed, so the copy is
  `cuMemcpyHtoD`-class: the driver bounces through its own staging. That is what the measured 4.39 GB/s
  reflects. A Zig-owned pinned staging ring with async copies is the optimisation lever (the cold-4-stream
  measurement is 4.56-6.11 GB/s, so the headroom is real), but load is a **one-time 15 s**, so simple wins
  first and the ring is a later, measured change — not a guess folded in now.
- **Exactly one owner of device memory.** The session owns the arena; Rust holds an opaque handle and calls
  close. No second allocator, no "temporary" shared ownership.

## Hard constraints

- The checkpoint path comes from `INFERNO_MODEL_DIR` only; no default path.
- A default suite run must never touch 132 GB. The 52 GB load stays behind `INFERNO_SHARD_LOAD=1`.
- Bulk paths take an arena: `std.testing.allocator` on a bulk path is G3-blocked and >1250× slower
  (measured 478 ms vs >600 s unfinished).
- Measured reality this must reproduce: 65,667,551,616 B in 14.955 s = 4.39 GB/s across 4 ranks,
  43,738 extents/rank, 61.1 GiB into VRAM, 47.7 GiB PLE table host-resident, **413,664 B headroom**.

## Alignment instrument

- Suite green; `weights.shard` and `weights.manifest` tests keep their assertions — these are the
  specification of what the pipeline guarantees (completeness, role coverage, extent verification,
  the documented geometry of the real checkpoint).
- The Rust pipeline must reproduce the same per-rank byte totals and the same witnesses on the same
  checkpoint; a difference is a finding, not a tolerance.
- New tests must fail if reverted: incomplete shard refused, extent mismatch caught, capacity
  overcommit refused before upload rather than at `cuMemAlloc`.

## Acceptance

Rust owns the pipeline; Zig keeps placement algebra and the byte reader, exposing both over the ABI.
Same byte totals and witnesses as I-017a on the real checkpoint; suite green.
