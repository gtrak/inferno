//! The real checkpoint's weights through the head of the forward (I-017c,
//! stage A).
//!
//! This is the first place real weights reach a kernel: `embed_tokens` (bf16,
//! gathered out of the read-only mapping) and `lm_head` (bf16, this rank's
//! tensor-parallel row slice, read out of the arena the load filled) are bound
//! by the core's own walk and run.
//!
//! **What the numbers below are, and are not.** They are real inference on real
//! bytes — real dtype, real arena offsets, real kernel — but they are *not* the
//! model's answer: there are no decoder layers and no final mixer, so the logits
//! are the head applied to the raw embedding row without the final RMSNorm. The
//! acceptance for this stage is only "finite, deterministic, plausible
//! magnitude". There is no golden token id for the real checkpoint here and
//! this file invents none.
//!
//! Every run maps 132 GB and copies 65.7 GB into four cards, so it is behind
//! `INFERNO_SHARD_LOAD=1` like the load itself, and the checkpoint is named by
//! `INFERNO_MODEL_DIR` only.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, Extent, LoadedModel, Session};

/// Context the plan is made for: the same 4,096 the load tests use, so the
/// hot/cold split is the measured one.
const CONTEXT_TOKENS: u32 = 4_096;

/// `manifest.Role.lm_head`, as its tag value (`weights/manifest.zig`).
const ROLE_LM_HEAD: u32 = 1;

/// The ids stage A runs. Fixed, small and inside the vocabulary: the point is
/// that two runs of the same ids agree, not which tokens they are.
const IDS: [u32; 6] = [9707, 1879, 2168, 13, 220, 16];

/// Whether the load was asked for. Without it this file reads no weights at
/// all, so a default `cargo test` never touches 132 GB.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

#[test]
fn the_real_embedding_and_head_produce_finite_deterministic_logits() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint("real logits") else {
        return;
    };
    let mut plan = Session::open(&directory, CONTEXT_TOKENS).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::new(CONTEXT_TOKENS);
    let report = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    assert_eq!(4, report.ranks.len());
    for rank in &report.ranks {
        assert_eq!(
            rank.copies.len() as u64,
            rank.extents,
            "rank {} issued {} copies for {} extents",
            rank.rank,
            rank.copies.len(),
            rank.extents
        );
    }

    // Rank 0 and rank 3: the head is row split by vocabulary, so the two must
    // bind different rows and say so.
    let mut bound: Vec<(u32, Vec<f32>)> = Vec::new();
    for rank in [0u32, 3u32] {
        let load = &report.ranks[rank as usize];
        assert_eq!(rank, load.device_index, "rank {rank} drives its own card");
        let extent = head_extent(&plan, rank);
        let rows = usize::try_from(extent.rows).expect("the row count fits a usize");
        let mut model = LoadedModel::open(&plan, &mut devices[rank as usize], rank, &load.copies)
            .expect("the walk and the arena agree");

        // A buffer for one token is refused, not truncated: the capacity the
        // core answers with is the whole rank's slice.
        let mut short = vec![0.0f32; 1];
        assert!(
            model.logits(&IDS[0..1], &mut short).is_err(),
            "rank {rank}: a one-row buffer must be refused"
        );

        let mut logits = vec![0.0f32; IDS.len() * rows];
        let stats = model
            .logits(&IDS, &mut logits)
            .expect("the head runs on real bytes");
        assert_eq!(IDS.len() as u32, stats.tokens);
        assert_eq!(rank, stats.rank);
        assert_eq!(extent.rows as u32, stats.rows);
        assert_eq!(extent.first_row as u32, stats.first_row);
        assert_eq!(stats.rows as u64 * 4, u64::from(stats.vocab));
        assert!(
            stats.hidden > 0,
            "rank {rank}: the head read a zero-width row"
        );
        assert_eq!(
            stats.embed_bytes,
            u64::from(stats.hidden) * 2 * IDS.len() as u64,
            "rank {rank}: the gather covered the wrong bytes"
        );
        // **The head's stored row is the checkpoint's packed layout, not
        // `hidden * 2`.** An NVFP4 row at hidden 2,560 is 1,280 code bytes plus 160
        // `ue4m3` scale bytes = 1,440 B, and this tensor carries two such planes,
        // 2,880 B/row - while unpacked bf16 would be 5,120. Deriving the expected
        // count from `hidden` is what made this assertion fail once the head
        // started being read packed (1,072,742,400 against 1,907,097,600); the
        // engine now reports the stored stride (`head_row_bytes`), so the
        // invariant is the one that actually matters: **one whole stored row per
        // token**, which still catches a partial, doubled or wrong-slice read.
        assert_eq!(
            stats.head_bytes,
            stats.head_row_bytes * u64::from(stats.rows) * IDS.len() as u64,
            "rank {rank}: the head read the wrong number of bytes"
        );
        assert!(
            stats.head_row_bytes * 2 >= u64::from(stats.hidden),
            "rank {rank}: a stored head row ({} B) is less than half a bf16 row at hidden {}",
            stats.head_row_bytes,
            stats.hidden
        );
        assert!(
            stats.head_row_bytes <= u64::from(stats.hidden) * 2,
            "rank {rank}: a stored head row ({} B) exceeds an unpacked bf16 row at hidden {}",
            stats.head_row_bytes,
            stats.hidden
        );
        assert!(stats.elapsed_ns > 0);

        // Determinism inside one process: the same ids, twice, bit for bit.
        let mut again = vec![0.0f32; IDS.len() * rows];
        let repeat = model.logits(&IDS, &mut again).expect("the head runs twice");
        assert_eq!(stats.rows, repeat.rows);
        assert_eq!(logits, again, "rank {rank}: two runs disagreed");

        let first_row = &logits[0..rows];
        let finite = first_row.iter().all(|value| value.is_finite());
        let max_abs = first_row
            .iter()
            .fold(0.0f32, |worst, value| worst.max(value.abs()));
        assert!(finite, "rank {rank}: a logit is not finite");
        assert!(max_abs > 0.0, "rank {rank}: every logit is zero");
        eprintln!(
            "rank {rank} (device {}): {rows} logit rows from vocabulary row {}, {} ids, \
             {} B gathered, {} B of lm_head read, {:.3} ms, finite {finite}, \
             max|logit| {max_abs:.4e}",
            stats.device_index,
            stats.first_row,
            stats.tokens,
            stats.embed_bytes,
            stats.head_bytes,
            stats.elapsed_ns as f64 / 1e6,
        );
        if rank == 0 {
            let head: Vec<String> = first_row[0..8]
                .iter()
                .map(|value| format!("{value:.6e}"))
                .collect();
            let bits: Vec<String> = first_row[0..8]
                .iter()
                .map(|value| format!("0x{:08X}", value.to_bits()))
                .collect();
            eprintln!("rank {rank} first 8 logits: {}", head.join(", "));
            eprintln!("rank {rank} first 8 logit bits: {}", bits.join(", "));
            // Stage A's numbers, pinned bit for bit. The head now runs inside
            // `exec.Model`'s BF16 branch rather than beside it, and the dispatch
            // was allowed on exactly one condition: the arithmetic did not move.
            //
            // Pinned as BITS, not as the run log's `{:.6e}` decimals: an f32
            // needs 9 significant digits to round-trip and that print gives 7,
            // so `-1.660156e-2` parses to `0xBC87FFFF` — one ULP off the value
            // it was copied from, and not even a BF16-representable one. Every
            // value out of this head is a BF16 product widened exactly, so its
            // low 16 bits are zero; a pin that is not BF16-exact cannot be a
            // value the head produced, and comparing against it measures the
            // log's print precision, not the arithmetic.
            // **Re-recorded 2026-12-07 when the head's weights became int8**
            // (`94c3370`, the dense tensor-core arm): three of the eight moved by
            // one bf16 ulp, because the head now reads a `q8` slice with `Q8_1`
            // activations instead of the e4m3 layout these were taken on. The
            // values are the head's own output, not a reference's - they pin the
            // arithmetic against accidental movement, so a legitimate change to
            // the head's dtype has to re-record them, and that is what this is.
            const RECORDED_BITS: [u32; 8] = [
                0xBC880000, 0xBB8B0000, 0xBB880000, 0xBC1D0000, 0xBC4F0000, 0xBC3A0000, 0xBC520000,
                0xBCAF0000,
            ];
            eprintln!(
                "rank {rank}: head logits, bit patterns: {:?}",
                first_row[0..8]
                    .iter()
                    .map(|value| format!("{:#010X}", value.to_bits()))
                    .collect::<Vec<_>>()
            );
            for (index, expected) in RECORDED_BITS.iter().enumerate() {
                assert_eq!(
                    *expected,
                    first_row[index].to_bits(),
                    "rank {rank}: logit {index} moved: recorded {expected:#010X}, now {:#010X}",
                    first_row[index].to_bits()
                );
            }
        }
        bound.push((stats.first_row, first_row.to_vec()));
    }

    assert_eq!(2, bound.len());
    assert_ne!(
        bound[0].0, bound[1].0,
        "two ranks bound the same vocabulary rows"
    );
    assert_ne!(
        bound[0].1, bound[1].1,
        "two vocabulary slices of lm_head produced identical logits"
    );
}

/// The checkpoint's directory, or a skip.
fn checkpoint(name: &str) -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint ({name})");
    }
    directory
}

/// The extent the walk emitted for this rank's `lm_head` slice.
///
/// Read off the plan rather than computed: its rows are the vocabulary divided
/// by the ranks and its first row is the rank's place in it, both of which are
/// the walk's answer and not this file's.
fn head_extent(plan: &Session, rank: u32) -> Extent {
    let extents = plan.extents(rank).expect("the rank's extents are readable");
    let mut found: Option<Extent> = None;
    for extent in extents {
        if extent.role == ROLE_LM_HEAD {
            assert!(found.is_none(), "the walk emitted lm_head twice");
            found = Some(extent);
        }
    }
    let extent = found.expect("the walk emits lm_head");
    assert!(extent.rows > 0);
    extent
}
