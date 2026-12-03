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
//! **The extent witness** is the report's identity, defined exactly as
//! `weights/shard.zig` defines it, so the two runs are comparable numbers:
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
//! Pass 1a (the CPU half) is the production parse of all 11 shards, its refusal
//! suite, and a cross-validation of every planned extent against that parse on
//! the real checkpoint (`host/tests/load_conformance.rs`).
//!
//! Pass 1b is the swap: [`pipeline`] maps the shards ([`mmap`]), sizes each
//! rank's arena from the core's own plan, copies through the core's device
//! session (`hw/load_session.zig`, because a driver call may only happen inside
//! `hw/`), and proves the bytes landed by comparing a device read-back with its
//! own mapping (`host/tests/load_real.rs`, behind `INFERNO_SHARD_LOAD=1`).
//!
//! # One hot-slab number per question
//!
//! This module reports what the core's plan says, and there are two plans in
//! the tree that a reader can confuse:
//!
//! * **the checkpoint's** — `weights/shard.zig` against the shipping NVFP4
//!   artifact, which at context 4,096 and 16.5 GB free is 3,442 hot slabs of
//!   6,144 once the forward's 52 MiB workspace (and the fixed region's page
//!   rounding) and the model's **measured** kernel-module footprint
//!   (25,165,824 B, `mem/module_reserve.zig`) are held back. That is the number
//!   a load reports, and the number this module's
//!   [`CoreRankPlan::hot_slabs`] carries. The shared expert is replicated whole
//!   (235,929,600 B more fixed weights, 86 slabs) and the stage-L terms cost
//!   15 more.
//! * **the design's** — `mem/placement.zig` against the requantised table I-020
//!   has to hit (1.65 GB of fixed weights instead of 6.82 GB, 2.61 MB slabs
//!   instead of 2.76 MB), which at the 262,144-token target is 4,431 hot.
//!
//! They differ because the *questions* differ: context (KV at 262k costs 3.17 GB
//! more a rank than at 4k), the fixed set (the dense path is still BF16 on
//! disk), and the slab size. `core/src/weights/shard.zig`'s test
//! "one hot-slab number per question" derives all four counts from those three
//! terms and fails if any of them drifts, so the tree cannot quietly grow a
//! third number.

pub mod ffi;
pub mod mmap;
pub mod pipeline;
pub mod safetensors;

pub use ffi::{
    BlockReport, CHUNK_BYTES, ColdSlabReport, CopyBaseline, CopyExtent, CoreLoadTotal,
    CoreRankPlan, DenseMode, DeviceSession, Extent, ForwardReport, Fp8ClassVerify, Fp8Verify,
    LayerTotalReport, LoadError, LoadFile, LoadedModel, LogitsStats, MixerReport, MoeReport,
    NO_SLAB, PhaseReport, PleReport, PrefillLimits, PrefillReport, Session, TensorReport,
    TierSlabReport, quantise_rows, verify_fp8, witness_fold,
};
pub use mmap::{MapError, Shard, Shards};
pub use pipeline::{
    LoadOptions, LoadPipelineError, LoadReport, RankLoad, VERIFY_STRIDE, VERIFY_WINDOW,
    compare_extent, load, load_with,
};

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
