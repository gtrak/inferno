//! The load pipeline driving the real checkpoint through the device session
//! (issue I-038, pass 1b).
//!
//! Two halves, deliberately in one file so the cheap half is always compiled
//! next to the expensive one:
//!
//! * **the refusals** — a truncated shard, an overcommitted arena, a range
//!   outside the borrowed bytes, and a witness that can actually disagree. They
//!   run in the default suite and touch no checkpoint: they are the tests that
//!   have to fail if the pipeline is reverted to "trust the plan".
//! * **the real load** — 65,350,510,272 B into four cards, behind
//!   `INFERNO_SHARD_LOAD=1`, reproducing the recorded load baseline's byte
//!   totals, extent count and witness count on the same artifact.
//!
//! The checkpoint is never a build input and never a default path: `cargo test`
//! with no environment reads no weights at all.
//!
//! Device rule: five of the tests below touch a device — four on device 0, the
//! opt-in load on all four — and two of them reason about device 0's free VRAM
//! (one asks for a byte more than it measures, one asks for half of what a second
//! session just took), so every test that opens a device session holds [`device`]
//! for its whole body (I-043).

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use inferno_host::load::ffi::{EXTENT_MODE_E4M3, EXTENT_MODE_RAW};
use inferno_host::load::pipeline::{
    LoadOptions, checkpoint_directory, compare_extent, load, load_with, mapping_witness,
};
use inferno_host::load::{
    CopyExtent, DeviceSession, Extent, LoadError, MapError, NO_SLAB, Session, Shard, Shards,
    WITNESS_PRIME, extent_fingerprint, quantise_rows, verify_fp8, witness_fold,
};

/// Context the plan is made for here: 4,096 tokens, the figure I-017a's load
/// used. The KV term is why this matters — see the module doc of
/// `inferno_host::load`.
const CONTEXT_TOKENS: u32 = 4_096;

/// The recorded load baseline: 32,592,875,520 B in 6,826 extents per rank,
/// 8,148,218,880 B a rank, 15 read-back windows a rank, 480 hot slabs.
///
/// **Lane Q (I-049's first move, 2026-12-01) moved every number here by
/// choosing the hot/pool split.** The hot prefix the loader's walk produces is
/// a *layer* prefix (`walkExperts` numbers slabs `layer * 128 + local`), so at
/// the old rule (every slab that fits) 3,196 slabs were spent keeping layers
/// 0-24 warm while layers 25-47 were entirely cold — and the fetch pool that
/// had the rest of the VRAM was capped at one route (10 slabs). The plan now
/// keeps one token's route hot (`placement.hot_slab_preferred` = 480) and the
/// pool takes the returned 2,716 slabs; the sweep measured that movement at
/// 5,011 -> 3,492 cold fetches for a 16-token prefill and 3,041 -> 1,511 over
/// seven decode steps, with prompt A's greedy chain bit-identical. So a rank
/// copies 2,716 fewer slabs: 8,148,218,880 B in 6,826 extents, 15 read-back
/// windows per rank (every 512th extent), 480 hot slabs. **The hot count is
/// now a policy count, not the capacity**, so a page of module drift no longer
/// moves it: the resident set and the extent count are exact at the baseline's
/// free VRAM, and only drop (by whole slabs) when the rank is too small to
/// hold one route.
///
/// **I-031 M2 raised the forward bound from 5 to 66 tokens** so one prefill can
/// score ten natural-text rows behind the 55-token chat-template prefix. The
/// forward buffers grow 41,021,440 -> 488,628,224 B (+447,606,784 B of state a
/// rank) and the workspace 52 -> 88 MiB (the PLE block's per-token buffers outgrew
/// the pool's room), which costs 175 hot slabs (3,371 -> 3,196), 2,100 extents
/// (41,518 -> 39,418), 483,844,200 B resident a rank and 1,935,376,800 B across
/// the fleet. Recomputed from the plan, never loosened.
///
/// **Stage Q made the state term honest and moved every one of these numbers.**
/// The plan reserved 32,500,000 B of state (a 130 MB literal over four ranks)
/// and FP8 KV, while the carve spends bf16 KV and every layer's state on one
/// rank: 264,212,480 B beside the weights instead of 82,831,648 B. +181,380,832
/// B of reservation is 71 fewer hot slabs (3,442 -> 3,371), 852 fewer extents
/// (42,370 -> 41,518) and 196,302,504 B less resident per rank. The numbers
/// below are recomputed from that plan, not loosened.
///
/// I-017a's own figures were 65,667,551,616 B, 16,416,887,904 B and 3,556 hot.
/// The plan then kept the forward's 32 MiB workspace (plus the fixed region's
/// 2,304 B of page rounding) free before it kept a slab, so the arena could
/// carry the whole KV + state reservation instead of being trimmed to what the
/// hot set left over. The shared expert is now emitted whole on every rank:
/// +235,929,600 B of fixed weights a rank costs 86 slabs. Stage L then paid the
/// model's own kernel modules (25,165,824 B measured) and grew the workspace
/// for the routed block, which costs another 15 slabs: 3,458 -> 3,443 and
/// 42,562 -> 42,382 extents. Stage N raised the workspace to 52 MiB for the
/// driver's allocation granularity (the 48 MiB budget did not survive the
/// 2 MiB-rounded pool, tier mapping and staging), costing one more slab:
/// 3,442 and 42,370. These are recomputed from that plan, not loosened.
///
/// The resident set follows **free VRAM** below one route's worth (a rank too
/// small for the policy's 480 slabs clamps to what fits), so it is only held to
/// these figures when the measured free VRAM is the baseline's; anything else
/// is reported as a difference, because a difference here is a finding and not
/// a tolerance.
const BASELINE_FREE_VRAM: u64 = 16_514_613_248;
const BASELINE_EXTENTS: u64 = 6_826;
const BASELINE_RESIDENT: u64 = 8_148_218_880;
const BASELINE_TOTAL: u64 = 32_592_875_520;
const BASELINE_VERIFIED: u64 = 15;
const BASELINE_HOT_SLABS: u32 = 480;
const SLAB_COUNT: u32 = 6_144;

/// Whether the 52 GB load was asked for. Without it this file's real-load test
/// reports a skip, so a default suite run never touches the artifact.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

/// The device session every VRAM-touching test in this file shares, held for the
/// whole body of each.
///
/// Every premise here is a *quiet* card: the overcommit test asks for one byte
/// past the free VRAM it just measured and expects the core's capacity guard (a
/// live `cuMemGetInfo` inside the same call) to refuse it by name, and
/// [`the_capacity_guard_measures_free_vram_when_it_decides`] reasons about
/// exactly how much another session took. Cargo runs this binary's tests in
/// parallel (24 threads here), and two of them allocate a 1 MiB arena on device
/// 0 — 2 MiB in the driver's granularity — so without this lock that arena lands
/// between a test's measurement and the guard's, the request stops being past the
/// ceiling, and `cuMemAlloc` grants it instead of refusing it. Measured on this
/// machine before the lock existed: 4 failures in 20 runs at the default thread
/// count, 0 in 20 with `--test-threads=1` (I-043).
///
/// The lock cannot cover a second *process* on the card, which is why the rule is
/// that a lane owns the cards it tests.
///
/// A poisoned lock is recovered because one failed test must not turn every
/// later test into a poisoned-lock panic — the same rule as
/// `host/tests/decode_loop.rs`.
fn device() -> MutexGuard<'static, ()> {
    static DEVICE: Mutex<()> = Mutex::new(());
    DEVICE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A directory this test owns, removed when the guard drops.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn new(name: &str) -> Scratch {
        let path = std::env::temp_dir().join(format!("inferno-load-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("the scratch directory is created");
        Scratch { path }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn a_shard_that_still_declares_more_header_than_it_holds_is_refused() {
    // The partially-downloaded shape: a prefix that promises a header the file
    // does not contain. Mapping it and reading on would put garbage in the
    // arena, so the refusal has to happen here, before a device is touched.
    let scratch = Scratch::new("truncated");
    let path = scratch.path.join("model-00001-of-00011.safetensors");
    let mut image = 4_096u64.to_le_bytes().to_vec();
    image.extend_from_slice(b"{\"weight\":");
    std::fs::write(&path, &image).expect("the truncated shard is written");
    let shard = Shard::open(&scratch.path, "model-00001-of-00011.safetensors")
        .expect("the file maps; a short file is still a mapping");
    let refused = shard.parse();
    assert!(
        matches!(refused, Err(MapError::Parse(_))),
        "a header past the end of the file must be a parse refusal, got {refused:?}"
    );
}

#[test]
fn a_range_past_the_borrowed_bytes_is_refused_before_the_call() {
    let _device = device();
    let Ok(mut device) = DeviceSession::open(0) else {
        eprintln!("SKIP: no CUDA device");
        return;
    };
    let arena_bytes = 1 << 20;
    device.arena(arena_bytes).expect("a 1 MiB arena fits");
    let base = vec![7u8; 4_096];
    // One byte past the end of what the caller lent: the source-side bound the
    // core cannot see, so the client checks it.
    let outside = [CopyExtent {
        src_offset: 4_096,
        dst_offset: 0,
        len: 1,
        dst_len: 1,
        row_bytes: 2,
        mode: EXTENT_MODE_RAW,
    }];
    assert!(matches!(
        device.copy(&outside, &base),
        Err(LoadError::InvalidArgument)
    ));
    // And a destination past the arena is the core's refusal.
    let too_far = [CopyExtent {
        src_offset: 0,
        dst_offset: arena_bytes - 512,
        len: 1_024,
        dst_len: 1_024,
        row_bytes: 2,
        mode: EXTENT_MODE_RAW,
    }];
    assert!(matches!(
        device.copy(&too_far, &base),
        Err(LoadError::OutOfRange)
    ));
    // A witness window past the arena is refused too, so a verification cannot
    // read somebody else's bytes.
    assert!(matches!(
        device.witness(arena_bytes, 4_096),
        Err(LoadError::OutOfRange)
    ));
}

/// The capacity guard refuses a request past the free VRAM it measures when it
/// decides, and the refusal names itself.
///
/// **The code is the assertion, not the refusal.** This test used to assert
/// `LoadError::Refused`, and that is why mutation B2 — delete the guard — left it
/// green: a `cuMemAlloc` out-of-memory abort answers `Refused` too, so the test
/// could not tell a guard that refused from an allocator that failed, and its old
/// comment said as much. `LoadError::Capacity` can only come from the guard, so
/// deleting the guard turns this red (I-052).
///
/// **What it depends on, stated instead of implied.** Both figures are live: this
/// test's `free_vram()` and the guard's own `cuMemGetInfo`, taken later inside the
/// same call. The guard also budgets the *page-rounded* request,
/// so its ceiling sits up to 4,095 B below `free + 1` even when the two
/// measurements agree exactly — only a page-sized release of VRAM in that window
/// could make the request fit, which is what holding [`device`] buys inside this
/// binary (I-043: 4 failures in 20 runs before the lock).
#[test]
fn an_overcommitted_arena_is_refused_before_anything_is_allocated() {
    let _device = device();
    let Ok(mut device) = DeviceSession::open(0) else {
        eprintln!("SKIP: no CUDA device");
        return;
    };
    let free = device.free_vram().expect("free VRAM is readable");
    assert!(free > 0);
    // One byte past what the guard measures: a request no allocator could grant
    // on this card, refused by the guard rather than by the driver.
    let refused = device.arena(free + 1);
    assert!(
        matches!(refused, Err(LoadError::Capacity)),
        "a request past the free VRAM ({free} B) must be refused by the capacity \
         guard, which is the only refuser that can report it: {refused:?}"
    );
    // Nothing was allocated by the refused call, so a sensible arena still fits
    // and a second arena is refused: exactly one owner of device memory.
    device.arena(1 << 20).expect("a small arena still fits");
    assert!(matches!(device.arena(1 << 20), Err(LoadError::Refused)));
}

/// The guard's ceiling is the free VRAM at the decision, not the figure the
/// session saw when it opened.
///
/// **This is the test for the staleness, and it is deterministic.** Two sessions
/// on one device: the second takes a gigabyte, so what the first can see moves
/// after the first one opened. The first then asks for a size that the *open-time*
/// figure would have allowed and the free VRAM now does not — half a gigabyte more
/// than is free. A guard that measures when it decides answers
/// [`LoadError::Capacity`]; a guard that kept the figure from `open` passes the
/// request to `cuMemAlloc`, which answers `Refused` and turns this red. That is
/// the cached-versus-live shape I-043 found in the test and I-052 found in the
/// guard, tested where the two numbers are guaranteed to differ instead of where
/// they merely might.
#[test]
fn the_capacity_guard_measures_free_vram_when_it_decides() {
    let _device = device();
    let Ok(mut first) = DeviceSession::open(0) else {
        eprintln!("SKIP: no CUDA device");
        return;
    };
    let before = first.free_vram().expect("free VRAM is readable");
    let Ok(mut second) = DeviceSession::open(0) else {
        eprintln!("SKIP: a second session on device 0 cannot open");
        return;
    };
    // A gigabyte the first session can no longer see: 6 % of the card, so it
    // fits, and 512 of the driver's 2 MiB pages, so the movement is not noise.
    const HOLD: u64 = 1 << 30;
    second.arena(HOLD).expect("a gigabyte fits a 16 GiB card");
    let now = first.free_vram().expect("free VRAM is readable");
    assert!(
        now + HOLD / 2 <= before,
        "the second session's {HOLD} B arena must take VRAM the first was using: \
         {before} B free before, {now} B after"
    );
    let refused = first.arena(now + HOLD / 2);
    assert!(
        matches!(refused, Err(LoadError::Capacity)),
        "a request {} B past the free VRAM at the decision must be refused by the \
         guard, which is the only refuser that can report capacity: {refused:?}",
        HOLD / 2
    );
}

#[test]
fn the_device_read_back_witness_can_disagree_with_the_mapping() {
    let _device = device();
    let Ok(mut device) = DeviceSession::open(0) else {
        eprintln!("SKIP: no CUDA device");
        return;
    };
    let arena_bytes = 1 << 20;
    device.arena(arena_bytes).expect("a 1 MiB arena fits");
    let mut base = vec![0u8; 8_192];
    for (index, byte) in base.iter_mut().enumerate() {
        *byte = (index % 251) as u8;
    }
    let extents = [CopyExtent {
        src_offset: 0,
        dst_offset: 0,
        len: 8_192,
        dst_len: 8_192,
        row_bytes: 2,
        mode: EXTENT_MODE_RAW,
    }];
    device.copy(&extents, &base).expect("the range copies");
    let landed = device.witness(0, 4_096).expect("the read-back answers");
    assert_eq!(
        witness_fold(&base[..4_096]),
        landed,
        "the copied bytes must fold to the same value as the mapping"
    );
    // Non-vacuity: a window holding different bytes folds to a different value,
    // so the comparison above is a check and not a constant.
    let elsewhere = device.witness(4_096, 4_096).expect("the read-back answers");
    assert_eq!(witness_fold(&base[4_096..]), elsewhere);
    assert_ne!(
        witness_fold(&base[..4_096]),
        elsewhere,
        "two windows that differ must not fold alike, or the check proves nothing"
    );
}

#[test]
fn the_real_checkpoint_loads_into_four_ranks_and_reproduces_the_baseline() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    // This test holds 15.6 GB a rank on all four cards — the very free VRAM the
    // other tests in this file measure — so it serialises with them.
    let _device = device();
    let Some(directory) = checkpoint_directory() else {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
        return;
    };
    let mut session = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let options = LoadOptions::new(CONTEXT_TOKENS);
    let report = load(&mut session, &directory, &options).expect("the load completes");
    assert_eq!(11, report.files);
    assert_eq!(4, report.ranks.len());

    for rank in &report.ranks {
        // The extent count follows free VRAM - one more 2 MiB page being held
        // by a concurrent test moves a slab - so the recorded baseline is only
        // asserted when this rank was planned against the baseline's free
        // VRAM. Anything else is reported below as a finding.
        if rank.free_at_open == BASELINE_FREE_VRAM {
            assert_eq!(BASELINE_EXTENTS, rank.extents, "rank {}", rank.rank);
            assert_eq!(BASELINE_VERIFIED, rank.verified, "rank {}", rank.rank);
        } else {
            eprintln!(
                "FINDING: rank {} was planned against {} B free, not the baseline \
                 {BASELINE_FREE_VRAM} B: {} extents, {} read back",
                rank.rank, rank.free_at_open, rank.extents, rank.verified,
            );
        }
        assert!(rank.bytes > 0, "rank {} copied nothing", rank.rank);
        assert!(
            rank.cross_checked,
            "rank {} was not cross-checked",
            rank.rank
        );
        assert!(rank.elapsed_ns > 0);
        assert_ne!(0, rank.mapping_witness, "rank {} has no witness", rank.rank);
        assert_eq!(rank.hot_slabs + rank.cold_slabs, SLAB_COUNT);
        eprintln!(
            "rank {} (device {}): {} B in {:.3} s, {} extents, {} verified bit-identical, \
             witness {:016x}, {} of {} slabs hot, {} B free at open, {} B free after",
            rank.rank,
            rank.device_index,
            rank.bytes,
            rank.elapsed_ns as f64 / 1e9,
            rank.extents,
            rank.verified,
            rank.mapping_witness,
            rank.hot_slabs,
            SLAB_COUNT,
            rank.free_at_open,
            rank.free_after,
        );
    }
    eprintln!(
        "load: {} B in {:.3} s = {:.2} GB/s across 4 ranks",
        report.bytes_total,
        report.elapsed_ns as f64 / 1e9,
        report.gigabytes_per_second(),
    );

    let measured = report.ranks[0].free_at_open;
    if report
        .ranks
        .iter()
        .all(|rank| rank.free_at_open == BASELINE_FREE_VRAM)
    {
        // Every rank saw the baseline's free VRAM, so the same resident set is
        // required: a difference is a finding, not a tolerance. The hot count
        // is the policy's, so the set does not move with the modules' page
        // rounding any more.
        assert_eq!(BASELINE_RESIDENT, report.ranks[0].bytes);
        assert_eq!(BASELINE_TOTAL, report.bytes_total);
        assert_eq!(BASELINE_HOT_SLABS, report.ranks[0].hot_slabs);
    } else {
        eprintln!(
            "note: free VRAM is {measured} B against the baseline's {BASELINE_FREE_VRAM} B, so the \
             resident set is not held to {} B (the extent count, the witness count and the \
             totals derived from the checkpoint are)",
            BASELINE_RESIDENT
        );
        // A rank planned against less free VRAM holds whole slabs fewer, so
        // its byte total differs from the baseline by whole shipped slabs and
        // nothing else. That is the coherence check: a non-slab difference
        // would be a sizing defect, not a placement decision. The slab size
        // is the core's own number, not one re-derived here.
        let slab_bytes = session.rank_plan(0).expect("rank 0 has a plan").slab_bytes;
        let mut lost: u64 = 0;
        for rank in &report.ranks {
            let fewer = BASELINE_RESIDENT.saturating_sub(rank.bytes);
            assert_eq!(
                fewer % slab_bytes,
                0,
                "rank {} copied {} B fewer than the baseline, which is not a \
                 whole number of {} B slabs",
                rank.rank,
                fewer,
                slab_bytes,
            );
            lost += fewer;
        }
        assert_eq!(
            BASELINE_TOTAL - lost,
            report.bytes_total,
            "the fleet total must be the baseline less the slabs the ranks gave up",
        );
        eprintln!(
            "note: {lost} B of expert slabs are in the host tier because a rank \
             saw less free VRAM"
        );
    }
}

#[test]
fn the_mapping_witness_depends_on_the_walk_order_and_the_fingerprint_does_not() {
    // The doc claims the witness's ordering is the walk's order. That claim is
    // only worth making if a re-ordering changes the value, so this writes a
    // two-tensor image, maps it and folds the same two ranges in both orders.
    let scratch = Scratch::new("order");
    let header = concat!(
        r#"{"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"#,
        r#""b":{"dtype":"U8","shape":[8],"data_offsets":[8,16]}}"#
    );
    let mut image = (header.len() as u64).to_le_bytes().to_vec();
    image.extend_from_slice(header.as_bytes());
    image.extend(0u8..16);
    let data_start = 8 + header.len() as u64;
    std::fs::write(scratch.path.join("tiny.safetensors"), &image).expect("the image is written");

    let names = [String::from("tiny.safetensors")];
    let shards = Shards::open(&scratch.path, &names).expect("the image maps");
    let parsed = shards
        .shard(0)
        .expect("one shard")
        .parse()
        .expect("it parses");
    assert_eq!(data_start, parsed.data_start);

    let first = extent(0, data_start, 8);
    let second = extent(0, data_start + 8, 8);
    let forward = mapping_witness(&shards, &[first, second]).expect("the forward order folds");
    let backward = mapping_witness(&shards, &[second, first]).expect("the reverse order folds");
    assert_ne!(
        forward, backward,
        "the witness is defined in the walk's order, so re-ordering it must change the value"
    );
    assert_eq!(
        extent_fingerprint(&[first, second]),
        extent_fingerprint(&[second, first]),
        "the fingerprint is the order-independent companion and must not move"
    );

    // And the fold covers the three bytes it claims to: the first, the last and
    // the middle of the range, in that order and nowhere else.
    let payload = &image[data_start as usize..];
    let expected = [payload[0], payload[7], payload[3]]
        .iter()
        .fold(0u64, |hash, byte| {
            hash.wrapping_mul(WITNESS_PRIME)
                .wrapping_add(u64::from(*byte))
        });
    assert_eq!(
        expected,
        mapping_witness(&shards, &[first]).expect("one range folds"),
        "the witness is first, last and middle byte of the range, in that order"
    );
}

/// One extent of the tiny image.
fn extent(file_index: u32, file_offset: u64, byte_len: u64) -> Extent {
    Extent {
        slot: file_offset,
        file_offset,
        byte_len,
        first_row: 0,
        rows: 1,
        file_index,
        slab: NO_SLAB,
        role: 0,
        layer: -1,
        slot_bytes: byte_len,
        mode: EXTENT_MODE_RAW,
        padding: 0,
    }
}

/// The class count and Part 1's provenance hash for the converted set: 301
/// tensors, 7,090,995,200 B BF16 -> 3,545,497,600 B E4M3 + 5,220,352 B scales.
///
/// The hash is `dense_fp8.Provenance`'s SHA-256 over the whitelist, the
/// per-row scales and the codes — Part 1's own value for this checkpoint, so a
/// verification that reproduces it from the **device** proves the resident set
/// is the set Part 1 measured and not a second one that happens to be the right
/// size.
const CONVERTED_MEMBERS: u32 = 301;
const PART_ONE_HASH: [u8; 32] = [
    0x30, 0xa4, 0x34, 0xfc, 0xbf, 0x59, 0x55, 0x6f, 0xde, 0x6a, 0xfb, 0xa7, 0x80, 0x76, 0x24, 0xf1,
    0xf4, 0xc8, 0x48, 0xa6, 0x51, 0x30, 0x31, 0x2f, 0xa6, 0x8e, 0x1c, 0x1d, 0xfd, 0xe9, 0xf2, 0x3d,
];

/// Whether the converted set was asked for: `verify_fp8` has nothing to verify
/// with `INFERNO_DENSE_FP8` unset, because then every extent is BF16.
fn dense_fp8_enabled() -> bool {
    std::env::var("INFERNO_DENSE_FP8").is_ok_and(|value| value != "0")
}

#[test]
fn a_corrupted_converted_extent_is_caught_by_the_quantised_comparison() {
    // The check I-090's exclusion removed: a converted extent's device bytes
    // are compared with what `dense_fp8.quantiseRow` produces for the same
    // source rows. Both halves matter - the comparison must pass on the bytes
    // the copy wrote, and it must go red when one of them is changed - or the
    // exclusion has been narrowed rather than replaced.
    let _device = device();
    let Ok(mut device) = DeviceSession::open(0) else {
        eprintln!("SKIP: no CUDA device");
        return;
    };
    let scratch = Scratch::new("converted");
    // One 8 x 4 BF16 tensor (64 B) and a one-byte probe tensor after it.
    let header = concat!(
        r#"{"w":{"dtype":"BF16","shape":[8,4],"data_offsets":[0,64]},"#,
        r#""probe":{"dtype":"U8","shape":[1],"data_offsets":[64,65]}}"#
    );
    let mut image = (header.len() as u64).to_le_bytes().to_vec();
    image.extend_from_slice(header.as_bytes());
    let weights_start = image.len() as u64;
    for row in 0..8u32 {
        for column in 0..4u32 {
            let value = (row as f32 + 1.0) * 0.03125 * (column as f32 - 1.5);
            let bits = ((value.to_bits() >> 16) as u16).to_le_bytes();
            image.extend_from_slice(&bits);
        }
    }
    let probe_at = image.len();
    image.push(0u8);
    std::fs::write(scratch.path.join("tiny.safetensors"), &image).expect("the image is written");

    let names = [String::from("tiny.safetensors")];
    let source = &image[weights_start as usize..][..64];
    let (codes, _scales) = quantise_rows(source, 8, 8).expect("the quantiser answers");
    // The probe byte is the *opposite* of the quantiser's first code, so the
    // corruption below is a real change: a probe that happened to equal the
    // code would make this test prove nothing.
    let probe = codes[0] ^ 0xff;
    std::fs::write(scratch.path.join("tiny.safetensors"), {
        let mut copy = image.clone();
        copy[probe_at] = probe;
        copy
    })
    .expect("the probe byte is written");
    let shards = Shards::open(&scratch.path, &names).expect("the image remaps");

    device.arena(1 << 20).expect("a 1 MiB arena fits");
    let extent = Extent {
        slot: 0,
        file_offset: weights_start,
        byte_len: 64,
        first_row: 0,
        rows: 8,
        file_index: 0,
        slab: NO_SLAB,
        role: 0,
        layer: -1,
        slot_bytes: 8 * 4 + 8 * 4,
        mode: EXTENT_MODE_E4M3,
        padding: 0,
    };
    device
        .copy(
            &[CopyExtent {
                src_offset: weights_start,
                dst_offset: 0,
                len: 64,
                dst_len: extent.slot_bytes,
                row_bytes: 8,
                mode: EXTENT_MODE_E4M3,
            }],
            &image,
        )
        .expect("the converted extent copies");
    let options = LoadOptions::new(4_096);
    compare_extent(&shards, &mut device, &extent, 0, &options)
        .expect("the device holds what the quantiser produces");

    // One byte over the first code, through the raw path: the codes region now
    // disagrees with the quantiser at element 0.
    device
        .copy(
            &[CopyExtent {
                src_offset: probe_at as u64,
                dst_offset: 0,
                len: 1,
                dst_len: 1,
                row_bytes: 0,
                mode: EXTENT_MODE_RAW,
            }],
            &image,
        )
        .expect("the corruption copies");
    let caught = compare_extent(&shards, &mut device, &extent, 0, &options);
    match caught {
        Err(inferno_host::load::LoadPipelineError::ConvertedMismatch { dst_offset, .. }) => {
            assert_eq!(0, dst_offset, "the mismatched code is the first one");
        }
        other => panic!("a corrupted converted code must be reported, got {other:?}"),
    }
}

#[test]
fn the_converted_set_reads_back_byte_identical_to_the_quantiser() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    if !dense_fp8_enabled() {
        eprintln!("SKIP: set INFERNO_DENSE_FP8=1 to load the converted set");
        return;
    }
    let _device = device();
    let Some(directory) = checkpoint_directory() else {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
        return;
    };
    let mut session = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4u32)
        .map(DeviceSession::open)
        .collect::<Result<_, _>>()
        .expect("four device sessions open");
    let loaded = load_with(
        &mut session,
        &directory,
        &LoadOptions::new(CONTEXT_TOKENS),
        &mut devices,
    )
    .expect("the converted set loads");
    let verify = verify_fp8(&session, &mut devices).expect("the converted set verifies");
    eprintln!(
        "dense fp8 verify: {} members, {} extents over {} ranks, {} B codes + {} B scales, \
         {} classes in {:.3} s",
        verify.members,
        verify.extents,
        verify.ranks,
        verify.codes_bytes,
        verify.scale_bytes,
        verify.classes,
        verify.elapsed_ns as f64 / 1e9,
    );
    for tally in &verify.per_class {
        if tally.members == 0 {
            continue;
        }
        eprintln!(
            "  class {}: {} tensors, {} rows, {} B codes, {}",
            tally.class,
            tally.members,
            tally.rows,
            tally.codes_bytes,
            if tally.matched == 1 {
                "byte-identical"
            } else {
                "MISMATCH"
            }
        );
    }
    assert_eq!(CONVERTED_MEMBERS, verify.members);
    assert_eq!(4, verify.ranks);
    assert_eq!(
        1, verify.matched,
        "every converted byte must match the quantiser"
    );
    assert_eq!(
        PART_ONE_HASH, verify.source_hash,
        "the host quantisation must reproduce Part 1's provenance hash"
    );
    assert_eq!(
        verify.device_hash, verify.source_hash,
        "the set read back off the device must hash to Part 1's value"
    );
    assert!(loaded.bytes_total > 0);
}
