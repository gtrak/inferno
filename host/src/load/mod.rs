//! The weight-loading pipeline (issue I-038).
//!
//! Loading is bulk, once, and dominated by `mmap` lifetimes and slice indexing
//! into mappings, so it belongs here in Rust and not in the Zig hot path. Two
//! things deliberately stay on the other side of the boundary:
//!
//! * **the placement algebra** (`core/src/mem/placement.zig`). Its sizing
//!   formulas are imported by the kernels, so moving it would create the
//!   worst version of bug class #1: two sizing formulas drifting, now across a
//!   language boundary. Rust decides *what* is loaded and *where* it goes; Zig
//!   answers *how big* and *with what stride*, as records. No size is
//!   re-derived here, ever.
//! * **the fixture-grade reader** in Zig, which serves the tiny fixture and the
//!   quantisation goldens. That is a different artifact from the 132 GB
//!   checkpoint, so [`safetensors`] is not a second parser doing the same job.
//!
//! # The two instruments
//!
//! **The witness** is the byte-level proof that the bytes landed. It is defined
//! as `weights/shard.zig` defines it, and the definition is fixed here so the
//! two implementations cannot be "close enough":
//!
//! ```text
//! witness = 0
//! for each extent, in the order the walk emits them:
//!     for each of the extent's first, last and middle byte:
//!         witness = witness * 1099511628211 + byte   (mod 2^64)
//! ```
//!
//! The order is load-bearing, so it is the walk's order and not a sorted one.
//! Its value is that a short copy, a misplaced slot or a wrong base offset all
//! change it while the byte count stays correct — the failure mode the first
//! version of the Zig loader actually had.
//!
//! **The extent fingerprint** ([`extent_fingerprint`]) is the order-independent
//! companion, FNV-1a 64 over the records sorted by
//! `(file_index, file_offset, first_row)`. It answers "is this the same set of
//! byte ranges" without depending on enumeration order, which is what lets a
//! future re-ordering for PCIe pacing be a measurable change rather than a
//! silent difference in the witness.
//!
//! # What is verified today
//!
//! Pass 1a (this module) is CPU-only: the production parse of all 11 shards,
//! its refusal suite, and a cross-validation of every planned extent against
//! that parse on the real checkpoint (`host/tests/load_conformance.rs`). The
//! mappings, the copy, the pacing and the read-back land in pass 1b behind a
//! device ABI, because exactly one side owns device memory and that side is
//! Zig.

pub mod ffi;
pub mod safetensors;

pub use ffi::{CoreLoadTotal, CoreRankPlan, Extent, LoadError, LoadFile, NO_SLAB, Session};

/// The witness's multiplier: FNV-1a's 64-bit prime, as `weights/shard.zig`
/// spells it.
pub const WITNESS_PRIME: u64 = 1_099_511_628_211;

/// FNV-1a 64 over one rank's extents, sorted so the value does not depend on
/// the order the walk emits them in.
///
/// The fields are the ones a copy is defined by: which file, where in the file,
/// how many bytes, and where they go. Two runs that agree on this agree on
/// every byte range and every destination slot.
pub fn extent_fingerprint(extents: &[Extent]) -> u64 {
    let mut sorted: Vec<&Extent> = extents.iter().collect();
    sorted.sort_by_key(|extent| (extent.file_index, extent.file_offset, extent.first_row));
    let mut hash: u64 = 0;
    for extent in sorted {
        for word in [
            extent.file_index as u64,
            extent.file_offset,
            extent.byte_len,
            extent.slot,
            extent.first_row,
            extent.rows,
            u64::from(extent.slab),
            u64::from(extent.role),
        ] {
            for byte in word.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(WITNESS_PRIME);
            }
        }
    }
    hash
}
