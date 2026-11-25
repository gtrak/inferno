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
//! * **the real load** — 65,527,459,008 B into four cards, behind
//!   `INFERNO_SHARD_LOAD=1`, reproducing the recorded load baseline's byte
//!   totals, extent count and witness count on the same artifact.
//!
//! The checkpoint is never a build input and never a default path: `cargo test`
//! with no environment reads no weights at all.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load, mapping_witness};
use inferno_host::load::{
    CopyExtent, DeviceSession, Extent, LoadError, MapError, NO_SLAB, Session, Shard, Shards,
    WITNESS_PRIME, extent_fingerprint, witness_fold,
};

/// Context the plan is made for here: 4,096 tokens, the figure I-017a's load
/// used. The KV term is why this matters — see the module doc of
/// `inferno_host::load`.
const CONTEXT_TOKENS: u32 = 4_096;

/// The recorded load baseline, measured with nothing else holding a CUDA
/// context: 65,527,459,008 B in 42,562 extents per rank, 16,381,864,752 B a
/// rank, 85 read-back windows a rank, 3,458 hot slabs.
///
/// I-017a's own figures were 65,667,551,616 B, 16,416,887,904 B and 3,556 hot.
/// The plan then kept the forward's 32 MiB workspace (plus the fixed region's
/// 2,304 B of page rounding) free before it kept a slab, so the arena could
/// carry the whole KV + state reservation instead of being trimmed to what the
/// hot set left over. The shared expert is now emitted whole on every rank:
/// +235,929,600 B of fixed weights a rank costs 86 slabs, so extents fall with
/// it (12 per slab). These are recomputed from that plan, not loosened.
///
/// The resident set follows **free VRAM**, so it is only held to these figures
/// when the measured free VRAM is the baseline's; anything else is reported as
/// a difference, because a difference here is a finding and not a tolerance.
const BASELINE_FREE_VRAM: u64 = 16_514_613_248;
const BASELINE_EXTENTS: u64 = 42_562;
const BASELINE_RESIDENT: u64 = 16_381_864_752;
const BASELINE_TOTAL: u64 = 65_527_459_008;
const BASELINE_VERIFIED: u64 = 85;
const BASELINE_HOT_SLABS: u32 = 3_458;
const SLAB_COUNT: u32 = 6_144;

/// Whether the 52 GB load was asked for. Without it this file's real-load test
/// reports a skip, so a default suite run never touches the artifact.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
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

#[test]
fn an_overcommitted_arena_is_refused_before_anything_is_allocated() {
    let Ok(mut device) = DeviceSession::open(0) else {
        eprintln!("SKIP: no CUDA device");
        return;
    };
    let free = device.free_vram().expect("the session measured free VRAM");
    assert!(free > 0);
    // One byte past what the session measured: the refusal has to be the
    // capacity check, not an out-of-memory abort at cuMemAlloc.
    assert!(matches!(device.arena(free + 1), Err(LoadError::Refused)));
    // Nothing was allocated by the refused call, so a sensible arena still fits
    // and a second arena is refused: exactly one owner of device memory.
    device.arena(1 << 20).expect("a small arena still fits");
    assert!(matches!(device.arena(1 << 20), Err(LoadError::Refused)));
}

#[test]
fn the_device_read_back_witness_can_disagree_with_the_mapping() {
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
        assert_eq!(BASELINE_EXTENTS, rank.extents, "rank {}", rank.rank);
        assert_eq!(BASELINE_VERIFIED, rank.verified, "rank {}", rank.rank);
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
        .all(|rank| rank.free_at_open == measured)
        && (measured as i128 - BASELINE_FREE_VRAM as i128).unsigned_abs() < 64 << 20
    {
        // The same free VRAM as I-017a, so the same resident set is required:
        // a difference is a finding, not a tolerance.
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
        let per_rank = report.ranks[0].bytes;
        assert!(
            report.ranks.iter().all(|rank| rank.bytes == per_rank),
            "the four ranks must copy the same byte total: {per_rank} vs {:?}",
            report
                .ranks
                .iter()
                .map(|rank| rank.bytes)
                .collect::<Vec<u64>>()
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
    }
}
