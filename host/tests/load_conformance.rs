//! The production Rust parse against the Zig walk, on the real checkpoint
//! (issue I-038, pass 1a).
//!
//! Two readers now see the same 132 GB artifact: the Rust parser, which is the
//! production one, and the Zig walk, which still decides what each rank copies.
//! That is not a wart to be removed later — it is the strongest oracle either
//! reader can have, and it stays after the walk moves to Rust as the proof that
//! the ported classification still agrees with the one it replaced.
//!
//! The claim tested here is **agreement, not a tolerance**: for every extent of
//! every rank, the range the walk planned is a range the Rust parse of the same
//! file can account for — right file, right tensor, right row, right length —
//! and the bytes the walk does *not* copy split into exactly the two groups the
//! placement names: the gather-only mapping, and the deferred tensors.
//!
//! Gated on **both** markers, `INFERNO_MODEL_DIR` and `INFERNO_SHARD_LOAD=1`.
//! `INFERNO_MODEL_DIR` alone used to be the whole gate, and that is exactly how
//! this file's two device totals stayed stale for a month: `tools/gate.sh` runs
//! checkpoint-gated files through `tools/real_checkpoint_gate.py`, whose
//! discovery looks for the load marker, so no gate step ever ran this file
//! (I-103). It reads the 11 headers (a few MiB) and never a payload byte, and a
//! plan does the dense-E4M3 conversion preview (~15 s a rank) — cheap enough to
//! run in every checkpoint gate. The 52 GB load stays behind pass 1b.
//!
//! **The device totals here are derived, never recorded.** A byte total in the
//! checkpoint's own dtype is a property of the checkpoint and may be a
//! constant; one that sizes what a rank *holds on the device* is a property of
//! the dense default as well, and I-089 flipped it (BF16 → E4M3) under two of
//! them. `a_device_total_derived_from_the_extents_follows_the_dense_conversion`
//! is what stops the derivations decaying back into literals.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use inferno_host::load::safetensors::{ParsedFile, read_file};
use inferno_host::load::{
    CoreRankPlan, DenseMode, Extent, LoadError, NO_SLAB, Session, extent_fingerprint,
};

/// Which rank opens which rows of one tensor: `(rank, first_row, rows)`.
type RowRanges = Vec<(u32, u64, u64)>;

/// Context length the plan is made for, as `weights/shard.zig`'s test does.
const CONTEXT_TOKENS: u32 = 4_096;

/// The recorded load baseline, measured on this machine with nothing else
/// holding a CUDA context: 32,592,875,520 B in 6,826 extents per rank.
///
/// **Lane Q (I-049's first move, 2026-12-01) moved every number here.** The
/// hot prefix the walk produces is a *layer* prefix (`walkExperts` numbers
/// slabs `layer * 128 + local`), so the old rule (keep every slab that fits)
/// spent 3,196 slabs on layers 0-24 while layers 25-47 were entirely cold and
/// the fetch pool held 10 slabs. The plan now keeps one token's route hot
/// (`placement.hot_slab_preferred` = 480) and the pool takes the returned
/// 2,716 slabs; the sweep measured cold fetches 5,011 -> 3,492 over a 16-token
/// prefill and 3,041 -> 1,511 over seven decode steps, ids unchanged. A rank
/// therefore copies 8,148,218,880 B in 6,826 extents. **The hot count is a
/// policy count now, not the capacity**, so the resident set no longer moves
/// with the measured modules' page rounding.
///
/// **I-031 M2 raised the forward bound from 5 to 66 tokens** so one prefill can
/// score ten natural-text rows behind the 55-token chat-template prefix. The
/// forward buffers grow 41,021,440 -> 488,628,224 B (+447,606,784 B of state a
/// rank) and the workspace 52 -> 88 MiB (the PLE block's per-token buffers outgrew
/// the pool's room), which costs 175 hot slabs (3,371 -> 3,196), 2,100 extents
/// (41,518 -> 39,418), 483,844,200 B resident a rank and 1,935,376,800 B across
/// the fleet. Recomputed from the plan, never loosened.
///
/// I-017a's resident figure was 16,416,887,904 B per rank (65,667,551,616 B for
/// the fleet) with 3,556 slabs hot. The plan then held the forward's 32 MiB
/// workspace, plus the fixed region's page rounding, free before it kept a
/// slab, which cost exactly 12 slabs and let the arena carry the whole KV +
/// state reservation. The shared expert is now emitted whole on every rank
/// (`weights/shard.zig::walkMoe`), which adds 235,929,600 B of fixed weights a
/// rank and gives back 86 hot slabs. I-017c stage L added the **measured**
/// modules term (25,165,824 B a rank, `mem/module_reserve.zig`) and grew the
/// workspace to 48 MiB for the routed block's fetch pool and staging: the
/// three terms move the load to 3,442 hot slabs, 42,370 extents (12 per slab)
/// and 16,337,627,568 B resident a rank. Stage N raised the workspace to 52 MiB
/// for the driver's allocation granularity, which costs one more slab. **Stage
/// Q** replaced the 130 MB state literal and the FP8 KV term with the state the
/// carve actually spends (bf16 KV + every layer's state on one rank), which cost
/// 71 more slabs at the time. I-031 M2 then raised the forward bound to 66
/// tokens and the workspace to 88 MiB: 3,196 hot, 39,418 extents,
/// 15,657,480,864 B resident a rank. The totals below are recomputed from that
/// plan, not loosened.
///
/// The resident set and the extent count follow **free VRAM** only below one
/// route's worth (a rank too small for the policy's 480 slabs clamps to what
/// fits), so they are only held to these figures when the measured free VRAM
/// is the baseline's. Anything else is reported as a difference, because a
/// difference here is a finding and not a tolerance. The totals below them are
/// properties of the checkpoint and are always held.
const BASELINE_FREE_VRAM: u64 = 16_514_613_248;
const BASELINE_EXTENTS: u64 = 6_826;
const BASELINE_RESIDENT: u64 = 8_148_218_880;
const BASELINE_TOTAL: u64 = 32_592_875_520;
const BASELINE_HOT_SLABS: u32 = 480;

/// Properties of the checkpoint itself: 132.6 GB of payload, 11 shards, and the
/// figures that are the checkpoint's dtypes rather than the device's sizes.
///
/// These are the *only* byte totals in this file that may be constants, because
/// none of them moves when the dense default does. The two that used to sit here
/// — `CHECKPOINT_ON_DEVICE` = 23,808,182,016 (one rank's device set in
/// tensor-parallel mode) and `REPLICA_DENSE_EXTRA` = 1,802,895,360 — were
/// measured in BF16 **before I-089 made dense E4M3 the default**, and stayed
/// 2,639,851,008 B a rank too high (exactly `convertedBytesFreed()`) with
/// nothing in the gate running this file to say so (I-103). They are derived
/// from the extents the plan hands the loader now; see the helpers below.
const CHECKPOINT_PAYLOAD: u64 = 132_639_846_394;
const CHECKPOINT_FILES: usize = 11;
const CHECKPOINT_MAPPING: u64 = 52_471_644_442;
/// Bytes the manifest defers from a load: the vision tower alone, 333 tensors.
///
/// The MTP draft module (3,101 tensors, 2,698,026,496 B) was in this total
/// until MTP-2 step 1 (`ecce1a2`) made it a role of its own — walked whole on the
/// last stage when `INFERNO_MTP_K > 0` and refused at any other rank count — so
/// the manifest's own reconciliation is 299,545 tensors = 296,111 text + 3,101
/// mtp + 333 deferred. This constant was left at the pre-MTP-2 sum
/// (897,862,112 + 2,698,026,496 = 3,595,888,608) and went red the moment main
/// carried that commit: `totals.deferred_bytes` is the vision tower again.
const CHECKPOINT_DEFERRED: u64 = 897_862_112;
/// Bytes of the MTP draft module (3,101 `mtp.*` tensors), a role of its own
/// since MTP-2 step 1 (`ecce1a2`). It is not in `deferred_bytes` and it is not
/// in any rank's extents when `INFERNO_MTP_K` is off, so the union leftover
/// check names it as its own term; this constant pins the module's size.
const CHECKPOINT_MTP_BYTES: u64 = 2_698_026_496;
const SLAB_BYTES: u64 = 2_764_824;
const SLAB_COUNT: u32 = 6_144;

/// Source bytes, in the checkpoint's own dtype, of every non-slab tensor a
/// tensor-parallel rank holds. A property of the checkpoint and the mode, so the
/// dense default cannot move it; the extent totals below prove it still holds.
const RANK_FIXED_SOURCE: u64 = 6_821_103_360;

/// The checkpoint's vocabulary and hidden width, for the whole-view checks.
const VOCAB: u64 = 248_320;
const HIDDEN: u32 = 2_560;

/// `manifest.Role` tags this test names, in declaration order.
const ROLE_LM_HEAD: u32 = 1;
const ROLE_LINEAR_ATTN: u32 = 9;

/// An extent mode this test reads: verbatim source bytes.
const EXTENT_MODE_RAW: u32 = 0;

/// The checkpoint's directory, or `None` when `INFERNO_MODEL_DIR` names none.
///
/// There is no default path: a 132 GB artifact is named by whoever asks.
fn checkpoint_directory() -> Option<PathBuf> {
    let directory = PathBuf::from(std::env::var("INFERNO_MODEL_DIR").ok()?);
    if directory.join("model.safetensors.index.json").is_file() {
        Some(directory)
    } else {
        None
    }
}

/// Whether the load was asked for. Both markers are required: the load marker is
/// what `tools/real_checkpoint_gate.py` discovers and sets, so a file that names
/// only the directory is invisible to the gate (I-103).
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

/// The checkpoint directory when this file's gate is open, or `None` after one
/// `SKIP real-checkpoint` line naming the marker that is missing.
fn gated_checkpoint(test: &str) -> Option<PathBuf> {
    if !shard_load_enabled() {
        eprintln!(
            "SKIP real-checkpoint test {test}: INFERNO_SHARD_LOAD is not 1, so the plan \
             this file checks is not made. `tools/gate.sh` runs this file through \
             tools/real_checkpoint_gate.py and fails if it skips there (I-103)."
        );
        return None;
    }
    let Some(directory) = checkpoint_directory() else {
        eprintln!(
            "SKIP real-checkpoint test {test}: INFERNO_MODEL_DIR names no checkpoint \
             (no model.safetensors.index.json)"
        );
        return None;
    };
    Some(directory)
}

// --- derived byte totals ----------------------------------------------------
//
// One rank's device set is the fixed region at the size it occupies on the
// device plus every slab it owns. The extents are the one place that size is
// visible per tensor: `byte_len` is the checkpoint's dtype and `slot_bytes` is
// what the arena holds, which differ exactly when the dense-E4M3 conversion
// claims the tensor. Deriving from them means the totals follow the shipped
// dense default instead of recording one.

/// Whether this extent is part of an expert slab rather than the fixed region.
fn is_slab(extent: &Extent) -> bool {
    extent.slab != NO_SLAB
}

/// Device bytes of the fixed region: every non-slab extent at `slot_bytes`.
fn fixed_device_bytes(extents: &[Extent]) -> u64 {
    extents
        .iter()
        .filter(|extent| !is_slab(extent))
        .map(|extent| extent.slot_bytes)
        .sum()
}

/// Source bytes of the same region, in the checkpoint's own dtype.
fn fixed_source_bytes(extents: &[Extent]) -> u64 {
    extents
        .iter()
        .filter(|extent| !is_slab(extent))
        .map(|extent| extent.byte_len)
        .sum()
}

/// What the dense conversion frees a rank: source bytes of a converted extent
/// less the E4M3 codes and FP32 scales it becomes.
fn converted_bytes_freed(extents: &[Extent]) -> u64 {
    extents
        .iter()
        .filter(|extent| !is_slab(extent) && extent.slot_bytes != extent.byte_len)
        .map(|extent| extent.byte_len - extent.slot_bytes)
        .sum()
}

/// One rank's whole device set for the mode just planned: the fixed region at
/// its device size, plus **every** slab the rank owns — hot or cold — at the
/// shipped `slab_bytes`, because a cold slab is resident in the host tier and
/// still counted as the rank's device set.
fn device_bytes_checkpoint(extents: &[Extent], slab_count: u32, slab_bytes: u64) -> u64 {
    assert!(slab_count > 0);
    assert!(slab_bytes > 0);

    fixed_device_bytes(extents) + u64::from(slab_count) * slab_bytes
}

/// `lm_head`: the one role-1 tensor, and a whole extent in replica mode.
fn is_lm_head(extent: &Extent) -> bool {
    extent.role == ROLE_LM_HEAD
}

/// A GDN `out_proj`: [HIDDEN, 6144], the only role-9 tensor with `HIDDEN` rows.
/// Tensor-parallel mode splits it by output row; replica mode holds it whole.
fn is_out_proj(extent: &Extent) -> bool {
    extent.role == ROLE_LINEAR_ATTN && extent.rows == u64::from(HIDDEN)
}

/// The extra a replica rank pays over a tensor-parallel one: the `ranks - 1`
/// further copies of the two dense tensors the mode replicates whole, at the
/// size they occupy on the device. This is the figure that was recorded in BF16
/// as 1,802,895,360 and is 902,469,120 converted.
fn replica_dense_extra(extents: &[Extent], ranks: u64) -> u64 {
    assert!(ranks > 1);
    let whole: u64 = extents
        .iter()
        .filter(|extent| is_lm_head(extent) || is_out_proj(extent))
        .map(|extent| extent.slot_bytes)
        .sum();
    assert!(
        whole > 0,
        "the replicated dense tensors are not in the plan"
    );
    assert_eq!(
        0,
        whole % ranks,
        "the mode's extra does not divide by ranks"
    );

    whole / ranks * (ranks - 1)
}

#[test]
fn the_rust_parse_agrees_with_the_zig_walk_on_every_extent() {
    let Some(directory) =
        gated_checkpoint("load_conformance::the_rust_parse_agrees_with_the_zig_walk")
    else {
        return;
    };

    let mut session = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let files = session.files().expect("every file is typed");
    assert_eq!(
        CHECKPOINT_FILES,
        files.len(),
        "the checkpoint ships 11 weights files"
    );

    // The production parse, one file at a time. Nothing here reads a payload
    // byte: only the length prefix and the header are read off disk.
    let mut parsed: Vec<ParsedFile> = Vec::with_capacity(files.len());
    let mut payload: u64 = 0;
    for file in &files {
        let path = directory.join(&file.name);
        let header = read_file(&path).expect("the production parser accepts every real header");
        assert_eq!(file.file_bytes, header.file_len, "{} length", file.name);
        assert_eq!(file.header_bytes, header.header_len, "{} header", file.name);
        assert_eq!(
            file.data_start, header.data_start,
            "{} data start",
            file.name
        );
        assert_eq!(
            file.data_complete,
            header.header.data_complete(header.file_len),
            "{} completeness",
            file.name
        );
        let file_payload: u64 = header.header.tensors.iter().map(|one| one.byte_len).sum();
        assert_eq!(
            file_payload,
            file.file_bytes - file.data_start,
            "{}: the header accounts for its payload once",
            file.name
        );
        payload += file_payload;
        parsed.push(header);
    }

    // Zero asks the core to measure each rank's free VRAM; the decision itself
    // is the core's and comes back as records.
    let vram = vec![0u64; session.rank_count() as usize];
    match session.plan(&vram, DenseMode::TensorParallel) {
        Ok(()) => {}
        Err(LoadError::NoDevices) => {
            eprintln!("SKIP: the core sees fewer GPUs than ranks");
            return;
        }
        Err(error) => panic!("the checkpoint must fit the measured VRAM: {error}"),
    }
    let totals = session.totals().expect("a planned session has totals");
    assert_eq!(files.len() as u32, totals.files);
    assert_eq!(
        payload, totals.tensor_bytes,
        "the payload the parser sees is the payload the manifest sees"
    );
    assert_eq!(CHECKPOINT_PAYLOAD, totals.tensor_bytes);
    assert_eq!(CHECKPOINT_MAPPING, totals.mapping_bytes_checkpoint);
    assert_eq!(CHECKPOINT_DEFERRED, totals.deferred_bytes);
    assert_eq!(SLAB_BYTES, totals.slab_bytes);
    assert_eq!(SLAB_COUNT, totals.slab_count);

    let mut all_ranks: Vec<(u32, CoreRankPlan, Vec<Extent>)> = Vec::new();
    for rank in 0..session.rank_count() {
        let plan = session.rank_plan(rank).expect("every rank has a plan");
        let extents = session.extents(rank).expect("every rank has extents");
        assert_eq!(plan.extents, extents.len() as u64, "rank {rank}: count");
        let copied: u64 = extents.iter().map(|extent| extent.byte_len).sum();
        assert_eq!(
            plan.resident_bytes, copied,
            "rank {rank}: the plan's byte total is its extents' total"
        );
        check_extent_placement(rank, &extents, &parsed, &plan);
        // The fixed region from two directions: its source total is the
        // checkpoint's dtype and is held to the recorded figure, its device
        // total is whatever the extents say each tensor occupies now, and the
        // only difference between them is what the conversion frees.
        assert_eq!(
            RANK_FIXED_SOURCE,
            fixed_source_bytes(&extents),
            "rank {rank}: the fixed region is not every non-expert tensor in the \
             checkpoint's own dtype"
        );
        assert_eq!(
            fixed_device_bytes(&extents),
            plan.fixed_bytes,
            "rank {rank}: the fixed region's device bytes are not its extents' slot bytes"
        );
        assert_eq!(
            fixed_source_bytes(&extents) - fixed_device_bytes(&extents),
            converted_bytes_freed(&extents),
            "rank {rank}: the conversion is not the whole difference between the source and \
             device totals of the fixed region"
        );
        assert_eq!(SLAB_COUNT, plan.slab_count, "rank {rank}: slabs owned");
        if plan.vram_bytes == BASELINE_FREE_VRAM {
            // The hot count is the plan's policy count, not the capacity, so
            // the resident set and the extent count are exact here: a page of
            // module drift can no longer buy or cost a slab. This is the rule
            // `load_real` applies to a rank, stated per rank.
            assert_eq!(
                BASELINE_RESIDENT, plan.resident_bytes,
                "rank {rank}: the resident set is not the baseline's"
            );
            assert_eq!(
                BASELINE_EXTENTS, plan.extents,
                "rank {rank}: the extent count does not follow the hot set"
            );
            assert_eq!(
                BASELINE_HOT_SLABS, plan.hot_slabs,
                "rank {rank}: the hot set is not one token's route"
            );
        } else {
            eprintln!(
                "FINDING: rank {rank} was planned against {} B free VRAM, not the baseline \
                 {BASELINE_FREE_VRAM} B; {} extents and {} B resident, against \
                 {BASELINE_EXTENTS} and {BASELINE_RESIDENT}",
                plan.vram_bytes, plan.extents, plan.resident_bytes
            );
        }
        eprintln!(
            "rank {rank}: {} extents, {copied} B copied, {} B mapping, {} slabs hot of {}, \
             arena {} B of {} B vram, fingerprint {:016x}",
            extents.len(),
            plan.mapping_bytes,
            plan.hot_slabs,
            plan.slab_count,
            plan.arena_bytes,
            plan.vram_bytes,
            extent_fingerprint(&extents),
        );
        all_ranks.push((rank, plan, extents));
    }
    check_cross_rank_coverage(&all_ranks, &parsed);
    let mtp_bytes = parsed
        .iter()
        .flat_map(|file| file.header.tensors.iter())
        .filter(|tensor| tensor.name.starts_with("mtp."))
        .map(|tensor| tensor.byte_len)
        .sum::<u64>();
    assert_eq!(CHECKPOINT_MTP_BYTES, mtp_bytes);
    check_union_leftover(
        &all_ranks,
        &parsed,
        payload,
        totals.deferred_bytes,
        mtp_bytes,
    );

    // The checkpoint total, derived from one rank's extents rather than
    // recorded. This is the assertion that was `CHECKPOINT_ON_DEVICE`
    // = 23,808,182,016 — measured in BF16, 2,639,851,008 B a rank too high
    // from I-089 until I-103 — and it is the same statement about the same
    // field, minus the way it went stale.
    let (_, plan_zero, extents_zero) = &all_ranks[0];
    assert_eq!(
        device_bytes_checkpoint(extents_zero, plan_zero.slab_count, totals.slab_bytes),
        totals.device_bytes_checkpoint,
        "the plan's checkpoint total is not one rank's fixed extents at their device size \
         plus every slab it owns"
    );

    let extents_total: u64 = all_ranks.iter().map(|(_, plan, _)| plan.extents).sum();
    let resident_total: u64 = all_ranks
        .iter()
        .map(|(_, plan, _)| plan.resident_bytes)
        .sum();
    if all_ranks
        .iter()
        .all(|(_, plan, _)| plan.vram_bytes == BASELINE_FREE_VRAM)
    {
        // The fleet total is the per-rank figure four times: the hot set is a
        // policy count, so there is no per-rank module-page drift to absorb.
        let hot_total: u64 = all_ranks
            .iter()
            .map(|(_, plan, _)| u64::from(plan.hot_slabs))
            .sum();
        assert_eq!(u64::from(BASELINE_HOT_SLABS) * 4, hot_total);
        assert_eq!(
            BASELINE_TOTAL, resident_total,
            "the fleet's resident set is not the baseline"
        );
        assert_eq!(BASELINE_EXTENTS * 4, extents_total);
    }
    eprintln!(
        "checkpoint: {} B payload, {} B on device (one copy), {} B mapped, {} B deferred; \
         {extents_total} extents across {} ranks",
        totals.tensor_bytes,
        totals.device_bytes_checkpoint,
        totals.mapping_bytes_checkpoint,
        totals.deferred_bytes,
        all_ranks.len(),
    );
}

/// Every extent is inside the tensor the Rust parse says starts at that offset,
/// covers whole rows of it, and lands inside the arena the plan describes.
fn check_extent_placement(
    rank: u32,
    extents: &[Extent],
    parsed: &[ParsedFile],
    plan: &CoreRankPlan,
) {
    let mut slots: Vec<(u64, u64)> = Vec::with_capacity(extents.len());
    for extent in extents {
        let file = parsed.get(extent.file_index as usize).unwrap_or_else(|| {
            panic!(
                "rank {rank}: file_index {} is past the end",
                extent.file_index
            )
        });
        let tensor = file
            .header
            .tensor_containing(extent.file_offset, extent.byte_len)
            .unwrap_or_else(|| {
                panic!(
                    "rank {rank}: {} B at file {} offset {} is inside no tensor",
                    extent.byte_len, extent.file_index, extent.file_offset
                )
            });
        // A row range of a row-major tensor is a byte range, and this is the
        // arithmetic both sides must agree on.
        let row_bytes = tensor.row_bytes();
        assert_eq!(
            extent.byte_len,
            extent.rows * row_bytes,
            "rank {rank}: {} covers {} rows of {row_bytes} B, not {} B",
            tensor.name,
            extent.rows,
            extent.byte_len
        );
        assert_eq!(
            extent.file_offset,
            tensor.file_offset + extent.first_row * row_bytes,
            "rank {rank}: {} does not start at row {}",
            tensor.name,
            extent.first_row
        );
        assert!(
            extent.first_row + extent.rows <= tensor.dims.rows(),
            "rank {rank}: {} rows {}..{} of {}",
            tensor.name,
            extent.first_row,
            extent.first_row + extent.rows,
            tensor.dims.rows()
        );
        assert_eq!(
            0,
            extent.slot % plan.alignment_bytes,
            "rank {rank}: {} lands on slot {}, which is not {}-byte aligned",
            tensor.name,
            extent.slot,
            plan.alignment_bytes
        );
        assert!(
            extent.slot_bytes <= extent.byte_len,
            "rank {rank}: {} occupies {} B on the device for {} B of source",
            tensor.name,
            extent.slot_bytes,
            extent.byte_len
        );
        if extent.slot_bytes == extent.byte_len {
            assert_eq!(
                EXTENT_MODE_RAW, extent.mode,
                "rank {rank}: {} is not converted but its slot is a different size",
                tensor.name
            );
        }
        // The destination range is `slot_bytes`, not `byte_len`: a converted
        // extent writes the E4M3 codes and their scales, which is smaller than
        // the source range it came from. Asking where a packed extent ends with
        // a *source* length is the exact defect class I-101 and I-103 found on
        // the load path — here it invented a 158 MB overlap between `lm_head`'s
        // converted quarter and the extent that follows it.
        assert!(
            extent.slot + extent.slot_bytes <= plan.arena_bytes,
            "rank {rank}: {} ends at {} past the {} B arena",
            tensor.name,
            extent.slot + extent.slot_bytes,
            plan.arena_bytes
        );
        slots.push((extent.slot, extent.slot + extent.slot_bytes));
    }

    // No two extents of one rank may share a destination byte: a doubled slot
    // is exactly the corruption the read-back in pass 1b would have to catch
    // after the fact.
    slots.sort_unstable();
    for pair in slots.windows(2) {
        let (first_start, first_end) = pair[0];
        let (second_start, _) = pair[1];
        assert!(
            first_end <= second_start,
            "rank {rank}: extents overlap at {first_start}..{first_end} and {second_start}"
        );
    }
}

/// The bytes no rank copies are exactly the three groups the placement names:
/// the gather-only mapping, the deferred tensors, and the cold expert slabs in
/// the host tier.
///
/// Taken over the union of all ranks, because that is the only view in which the
/// accounting closes without the Rust side knowing a single tensor's role: a
/// replicated tensor is referenced four times, a tensor-parallel one four times
/// with a quarter each, and an expert-parallel one by exactly one rank. What is
/// left over is therefore the mapping, the deferred set, and the cold slabs —
/// and the placement's own figures have to add up to it, byte for byte.
fn check_union_leftover(
    all_ranks: &[(u32, CoreRankPlan, Vec<Extent>)],
    parsed: &[ParsedFile],
    payload: u64,
    deferred_bytes: u64,
    mtp_bytes: u64,
) {
    let mut referenced: HashMap<(u32, u64), ()> = HashMap::new();
    let mut cold_bytes: u64 = 0;
    for (_, plan, extents) in all_ranks {
        for extent in extents {
            let file = &parsed[extent.file_index as usize];
            let tensor = file
                .header
                .tensor_containing(extent.file_offset, extent.byte_len)
                .expect("the placement check already proved containment");
            referenced.insert((extent.file_index, tensor.file_offset), ());
        }
        cold_bytes += u64::from(plan.cold_slabs) * plan.slab_bytes;
    }
    let mut referenced_bytes: u64 = 0;
    for (index, file) in parsed.iter().enumerate() {
        for tensor in &file.header.tensors {
            if referenced.contains_key(&(index as u32, tensor.file_offset)) {
                referenced_bytes += tensor.byte_len;
            }
        }
    }
    let never = payload - referenced_bytes;
    let mapping = all_ranks[0].1.mapping_bytes;
    assert_eq!(
        never,
        mapping + deferred_bytes + mtp_bytes + cold_bytes,
        "the parser counts {never} B no rank copies; the placement says {mapping} B mapping, \
         {deferred_bytes} B deferred, {mtp_bytes} B MTP and {cold_bytes} B of cold slabs"
    );
    eprintln!(
        "leftover: {never} B no rank copies = {mapping} B gathering from the mapping + \
         {deferred_bytes} B deferred + {mtp_bytes} B MTP (not walked with MTP off) + \
         {cold_bytes} B cold slabs in the tier"
    );
}

/// Each tensor is either copied whole by every rank (replicated) or split into
/// disjoint row ranges that tile it exactly once (tensor and expert parallel).
///
/// Checked across ranks, because a per-rank check cannot see a row copied by
/// two ranks or by none.
fn check_cross_rank_coverage(
    all_ranks: &[(u32, CoreRankPlan, Vec<Extent>)],
    parsed: &[ParsedFile],
) {
    // (file, tensor offset) -> (rank, rows) for every rank that opens it.
    let mut ranges: HashMap<(u32, u64), RowRanges> = HashMap::new();
    for (rank, _, extents) in all_ranks {
        for extent in extents {
            let file = &parsed[extent.file_index as usize];
            let tensor = file
                .header
                .tensor_containing(extent.file_offset, extent.byte_len)
                .expect("the placement check already proved containment");
            ranges
                .entry((extent.file_index, tensor.file_offset))
                .or_default()
                .push((*rank, extent.first_row, extent.rows));
        }
    }

    let ranks = all_ranks.len() as u64;
    let mut replicated: u64 = 0;
    let mut assigned: u64 = 0;
    let mut split: u64 = 0;
    for ((file_index, offset), mut per_rank) in ranges {
        let file = &parsed[file_index as usize];
        let tensor = file
            .header
            .tensors
            .iter()
            .find(|one| one.file_offset == offset)
            .expect("every row range came from a parsed tensor");
        let rows = tensor.dims.rows();
        let whole = |(_, first, covered): &(u32, u64, u64)| *first == 0 && *covered == rows;
        if per_rank.len() as u64 == ranks && per_rank.iter().all(whole) {
            replicated += 1;
            continue;
        }
        if per_rank.len() == 1 && per_rank.iter().all(whole) {
            // An expert's rows belong to exactly one rank.
            assigned += 1;
            continue;
        }
        // Otherwise the four ranks must partition the rows exactly once.
        per_rank.sort_unstable();
        assert_eq!(
            ranks,
            per_rank.len() as u64,
            "{}: only {} of {ranks} ranks open it, and not whole",
            tensor.name,
            per_rank.len()
        );
        let mut cursor: u64 = 0;
        for (rank, first, covered) in &per_rank {
            assert_eq!(
                *first, cursor,
                "{}: rank {rank} starts at row {first}, expected {cursor}",
                tensor.name
            );
            cursor += covered;
        }
        assert_eq!(
            rows, cursor,
            "{}: the ranks tile {cursor} of {rows} rows",
            tensor.name
        );
        split += 1;
    }
    eprintln!(
        "coverage: {replicated} tensors replicated, {assigned} assigned to one rank, \
         {split} split over {ranks} ranks; every other tensor left behind"
    );
}

/// Replica mode's plan, at the boundary: one rank holds every non-expert tensor
/// whole, the plan says which mode it is, and the expert slabs are untouched.
///
/// The whole-tensor claim is checked over the walk itself in
/// `weights/shard.zig`'s real-plan test; this one checks that the mode crosses
/// the ABI and that the two tensors the mode actually changes are whole in the
/// extent list the loader is handed.
#[test]
fn the_replica_plan_holds_the_dense_tensors_whole() {
    let Some(directory) =
        gated_checkpoint("load_conformance::the_replica_plan_holds_the_dense_tensors_whole")
    else {
        return;
    };
    let mut session = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let vram = vec![0u64; session.rank_count() as usize];
    match session.plan(&vram, DenseMode::Replica) {
        Ok(()) => {}
        Err(LoadError::NoDevices) => {
            eprintln!("SKIP: the core sees fewer GPUs than ranks");
            return;
        }
        Err(error) => panic!("the checkpoint must fit in replica mode: {error}"),
    }
    let totals = session.totals().expect("a planned session has totals");
    assert_eq!(CHECKPOINT_MAPPING, totals.mapping_bytes_checkpoint);
    assert_eq!(SLAB_BYTES, totals.slab_bytes);
    assert_eq!(SLAB_COUNT, totals.slab_count);

    let ranks = u64::from(session.rank_count());
    for rank in 0..session.rank_count() {
        let plan = session.rank_plan(rank).expect("every rank has a plan");
        let extents = session.extents(rank).expect("every rank has extents");
        assert_eq!(
            DenseMode::Replica as u32,
            plan.dense_mode,
            "rank {rank}: the plan does not name the mode it was sized for"
        );
        // Two directions again: the fixed region is every non-expert tensor in
        // the checkpoint's dtype (a recorded figure), and its device total is
        // the extents' own slot bytes. What the two used to be compared to —
        // `RANK_FIXED + REPLICA_DENSE_EXTRA`, both measured in BF16 — was the
        // same claim with the dense default baked in.
        assert_eq!(
            RANK_FIXED_SOURCE + REPLICA_DENSE_EXTRA_SOURCE,
            fixed_source_bytes(&extents),
            "rank {rank}: the fixed region is not every non-expert tensor whole"
        );
        assert_eq!(
            fixed_device_bytes(&extents),
            plan.fixed_bytes,
            "rank {rank}: the fixed region's device bytes are not its extents' slot bytes"
        );
        assert_eq!(
            fixed_source_bytes(&extents) - fixed_device_bytes(&extents),
            converted_bytes_freed(&extents),
            "rank {rank}: the conversion is not the whole difference between the source and \
             device totals of the fixed region"
        );
        // The extra the mode pays, at the size these tensors occupy now.
        let device_extra = replica_dense_extra(&extents, ranks);
        assert!(
            device_extra > 0,
            "rank {rank}: replica mode replicates no dense tensor"
        );
        eprintln!(
            "replica rank {rank}: {device_extra} B of replicated dense tensors on the device, \
             against {REPLICA_DENSE_EXTRA_SOURCE} B of source"
        );
        assert_eq!(SLAB_COUNT, plan.slab_count, "rank {rank}: slabs owned");
        assert_eq!(
            SLAB_COUNT,
            plan.hot_slabs + plan.cold_slabs,
            "rank {rank}: the hot/cold split must cover the placement's slabs"
        );
        assert!(plan.cold_slabs > 0, "rank {rank}: no cold tier");
        assert_eq!(
            u64::from(plan.cold_slabs) * plan.slab_stride_bytes,
            plan.tier_bytes,
            "rank {rank}: tier bytes are not the cold slabs"
        );
        assert_eq!(plan.extents, extents.len() as u64, "rank {rank}: count");
        let copied: u64 = extents.iter().map(|extent| extent.byte_len).sum();
        assert_eq!(
            plan.resident_bytes, copied,
            "rank {rank}: the plan's byte total is its extents' total"
        );
        // `lm_head` (role 1) is one whole extent: every vocabulary row on this
        // rank. The head's rows are the checkpoint's `vocab_size`.
        let mut heads = 0usize;
        let mut out_proj_whole = 0usize;
        for extent in &extents {
            if is_lm_head(extent) {
                heads += 1;
                assert_eq!(0, extent.first_row, "rank {rank}: head row offset");
                assert_eq!(VOCAB, extent.rows, "rank {rank}: head is not whole");
            }
            if is_out_proj(extent) {
                out_proj_whole += 1;
                assert_eq!(0, extent.first_row, "rank {rank}: out_proj row offset");
            }
        }
        assert_eq!(1, heads, "rank {rank}: lm_head is not one extent");
        // 36 GDN layers carry one `out_proj` each; every one is whole here.
        assert_eq!(36, out_proj_whole, "rank {rank}: out_proj is not whole");
        eprintln!(
            "replica rank {rank}: {} extents, {} B copied, {} hot of {} slabs, \
             fixed {} B, tier {} B",
            plan.extents,
            plan.resident_bytes,
            plan.hot_slabs,
            plan.slab_count,
            plan.fixed_bytes,
            plan.tier_bytes,
        );
    }
}

/// The additional fixed bytes replica mode pays a rank, **in the checkpoint's
/// own dtype**: three quarters of `lm_head` (248,320 x 2,560 bf16) and of the 36
/// GDN `out_proj` (2,560 x 6,144 bf16 each), which TP splits by output row.
///
/// Source bytes, so this cannot go stale with the dense default: on the device
/// the same set is 902,469,120 B, and `replica_dense_extra` derives that from
/// the extents.
const REPLICA_DENSE_EXTRA_SOURCE: u64 = 3 * (1_271_398_400 + 36 * 31_457_280) / 4;

/// The rank count comes from the core, so this crate never hard-codes it.
#[test]
fn an_unset_checkpoint_directory_is_an_error_not_a_default() {
    let missing = Path::new("/nonexistent-inferno-checkpoint");
    assert!(Session::open(missing, CONTEXT_TOKENS).is_err());
}

/// One synthetic extent, for the derivation checks below.
fn extent(slab: u32, role: u32, rows: u64, byte_len: u64, slot_bytes: u64) -> Extent {
    assert!(byte_len > 0);
    assert!(slot_bytes > 0);
    assert!(slot_bytes <= byte_len);

    Extent {
        slot: 0,
        file_offset: 0,
        byte_len,
        first_row: 0,
        rows,
        file_index: 0,
        slab,
        role,
        layer: -1,
        slot_bytes,
        mode: if slot_bytes == byte_len {
            EXTENT_MODE_RAW
        } else {
            1
        },
        padding: 0,
    }
}

/// The device totals are derived from the extents, and this test is what keeps
/// them derived.
///
/// It is device-free on purpose: it runs in every `cargo test`, so a derivation
/// that decays back into a literal fails immediately rather than on the next
/// checkpoint gate that happens to disagree. The numbers are small and
/// synthetic — a literal cannot satisfy the arithmetic (a source total that
/// stays put through a converted extent would read 504 B higher here, exactly
/// what `CHECKPOINT_ON_DEVICE` was 2,639,851,008 B too high by) — while the
/// checkpoint tests hold the real figures.
#[test]
fn a_device_total_derived_from_the_extents_follows_the_dense_conversion() {
    let extents = [
        // One fixed tensor the conversion claims: half the source plus a scale.
        extent(NO_SLAB, ROLE_LM_HEAD, VOCAB, 1_024, 520),
        // One fixed tensor it does not.
        extent(NO_SLAB, 8, 5, 64, 64),
        // One GDN `out_proj`, converted.
        extent(NO_SLAB, ROLE_LINEAR_ATTN, u64::from(HIDDEN), 4_096, 2_064),
        // Two of the three slabs the rank owns; the third is cold and is still
        // part of its device set.
        extent(0, 8, 12, SLAB_BYTES, SLAB_BYTES),
        extent(1, 8, 12, SLAB_BYTES, SLAB_BYTES),
    ];

    assert_eq!(5_184, fixed_source_bytes(&extents));
    assert_eq!(2_648, fixed_device_bytes(&extents));
    assert_eq!(2_536, converted_bytes_freed(&extents));
    assert_eq!(
        2_648 + 3 * SLAB_BYTES,
        device_bytes_checkpoint(&extents, 3, SLAB_BYTES)
    );
    // The same total from the source side is 2,536 B larger. A literal that
    // matched the checkpoint's BF16 figures would land here, so this is the
    // degradation the derivation exists to prevent.
    assert_ne!(
        5_184 + 3 * SLAB_BYTES,
        device_bytes_checkpoint(&extents, 3, SLAB_BYTES)
    );
    // Three quarters of `lm_head` plus `out_proj`, at their device sizes.
    assert_eq!(1_938, replica_dense_extra(&extents, 4));
}
