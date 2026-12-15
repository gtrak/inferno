//! The same forward twice must produce the same logits, at every chunk size.
//!
//! **The question this answers.** The shipped default runs a 16,384-token
//! chunk. Every wall and every quality number in the campaign is measured on
//! one forward of that shape, so a forward that is only *probably* the same
//! function of its inputs is not a product: the fetch pool beside the arena is
//! a cache, and a cache whose eviction order depends on how far the host has
//! run ahead of the device would make two runs of one binary disagree.
//!
//! **What is compared, and why bytes.** One row of 248,320 f32 logits — the
//! last position of the chunk, read back through `head_band`, which is the same
//! launch `prefill_logits_at` uses per band. Not a tolerance: two runs of the
//! same ids on the same tree must produce the same bytes, because nothing on the
//! path is a reduction whose order depends on scheduling. A tolerance here would
//! hide exactly the class of bug this file exists to see, which is a slot read
//! while it held another slab's bytes.
//!
//! **Cost and when it runs.** One load (52 GB across four cards, ~45 s) and two
//! forwards — 2 x ~25-40 s at a 16,384-token chunk. It is behind
//! `INFERNO_SHARD_LOAD=1` like every other real-checkpoint file, so a bare
//! `cargo test` never touches the checkpoint; `tools/real_checkpoint_gate.py`
//! names it.
//!
//! **Two processes, not just two calls.** A run-to-run difference *inside* one
//! process is what a stale cache would produce; a difference *between*
//! processes is what a pool sized from the driver's free-VRAM answer would
//! produce. The digest this file prints per run (`ROW-DIGEST ...`) is meant to
//! be diffed between two invocations of the same binary, and the assertion at
//! the end covers the in-process repeat.
//!
//! The chunk is `INFERNO_DET_CONTEXT` (default 16,384, the shipped chunk), and
//! the ids come from the campaign's own arm file for that chunk so a verdict
//! here names the same prompt a wall does.

use std::mem::size_of_val;
use std::path::PathBuf;
use std::time::Instant;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};

/// The shipped chunk, and what the evidence for this file was taken at.
const DEFAULT_CHUNK: u32 = 16_384;

/// `INFERNO_SHARD_LOAD=1` is the decision every real-checkpoint file makes: the
/// load copies 52 GB into four cards, so it is never incidental.
fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

/// The checkpoint, refused by name rather than silently skipped when the load
/// was asked for and the directory is not there: a run that compares 0 rows
/// must not report a pass.
fn requested_checkpoint() -> PathBuf {
    if let Some(directory) = checkpoint_directory() {
        return directory;
    }
    panic!(
        "I-102: INFERNO_SHARD_LOAD=1 asks for the real determinism run, but INFERNO_MODEL_DIR \
         names no directory holding model.safetensors.index.json, so no forward would run and a \
         pass would be vacuous"
    )
}

/// The chunk this run pins. The engine derives a chunk from the card's room
/// when `INFERNO_CHUNK_TOKENS` is absent; pinning it here is what makes the file
/// self-contained, exactly as `real_int8_tiles` pins its own.
fn chunk() -> u32 {
    let text = std::env::var("INFERNO_DET_CONTEXT").unwrap_or_default();
    if text.is_empty() {
        return DEFAULT_CHUNK;
    }
    match text.parse::<u32>() {
        Ok(value) if value > 0 => value,
        _ => panic!("INFERNO_DET_CONTEXT must be a positive token count, got {text:?}"),
    }
}

/// The campaign's arm file for this chunk: `.agents/perf/ids-<chunk>.txt`, one
/// id per line. The canonical 4,096 and the 16,384 arms are the ones every wall
/// in `CAMPAIGN-basalt.md` was measured on, so a verdict here is about the same
/// prompt those numbers were taken with. A chunk with no file of its own cycles
/// the 16,384 one, which is itself the canonical 4,096 arm four times over:
/// every size stays inside the same synthetic family.
fn ids_for(chunk: u32) -> Vec<u32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.agents/perf");
    let named = path.join(format!("ids-{chunk}.txt"));
    let file = if named.exists() {
        named
    } else {
        path.join("ids-16384.txt")
    };
    let text = std::fs::read_to_string(&file)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", file.display()));
    let ids: Vec<u32> = text
        .split_whitespace()
        .map(|token| {
            token
                .parse::<u32>()
                .unwrap_or_else(|error| panic!("{} holds {token:?}: {error}", file.display()))
        })
        .collect();
    assert!(!ids.is_empty(), "{} holds no ids", file.display());
    eprintln!(
        "determinism: {} ids from {}, {} distinct",
        ids.len(),
        file.display(),
        {
            let mut sorted = ids.clone();
            sorted.sort_unstable();
            sorted.dedup();
            sorted.len()
        }
    );
    let mut cycled: Vec<u32> = Vec::with_capacity(chunk as usize);
    while cycled.len() < chunk as usize {
        cycled.extend(ids.iter().copied());
    }
    cycled.truncate(chunk as usize);
    assert_eq!(cycled.len(), chunk as usize);
    cycled
}

/// FNV-1a-64 over a row's bytes: the digest two processes compare.
fn digest(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// One run of the forward under test: a reset (the model-level forward
/// continues whatever the caches hold), one forward of the whole chunk, and the
/// last row of its logits.
fn run_once(model: &mut LoadedModel, ids: &[u32], vocab: usize, band: u32, walk: u32) -> Vec<f32> {
    assert!(band > 0 && band <= 66);
    model.reset().expect("the model returns to its start");
    let started = Instant::now();
    let report = model.forward_ids(ids).expect("the chunk forward runs");
    let elapsed = started.elapsed();
    assert_eq!(
        1, report.all_finite,
        "a layer of the forward was not finite (mask {:#x})",
        report.layer_finite
    );
    assert_eq!(ids.len() as u32, report.tokens);
    let first = walk - band;
    let mut rows = vec![0.0f32; band as usize * vocab];
    model
        .head_band(first, band, &mut rows)
        .expect("the last band of the forward's logits reads back");
    let row = rows[(band as usize - 1) * vocab..].to_vec();
    assert!(row.iter().all(|value| value.is_finite()));
    assert!(row.iter().any(|value| *value != 0.0));
    let bytes: &[u8] = row_bytes(&row);
    eprintln!(
        "determinism: forward {:.3} s ({} tokens), device top-1 {}, ROW-DIGEST {:016x}",
        elapsed.as_secs_f64(),
        report.tokens,
        report.next_token,
        digest(bytes),
    );
    row
}

/// A `&[f32]`'s bytes, without pulling a dependency in: the row is f32 and the
/// comparison is byte-wise, so the reinterpretation is the point.
fn row_bytes(values: &[f32]) -> &[u8] {
    assert!(!values.is_empty());
    // SAFETY: `f32` has no padding and no invalid bit patterns, so every byte of
    // the slice is initialised and the reinterpretation reads only those bytes.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) }
}

/// The difference between two rows, as the evidence for this file states it:
/// how many of the values moved, and by how much.
struct Difference {
    values: usize,
    differing: usize,
    max_abs: f32,
    first: Option<usize>,
}

fn difference(left: &[f32], right: &[f32]) -> Difference {
    assert_eq!(left.len(), right.len());
    let mut out = Difference {
        values: left.len(),
        differing: 0,
        max_abs: 0.0,
        first: None,
    };
    for (index, (a, b)) in left.iter().zip(right).enumerate() {
        if a.to_bits() != b.to_bits() {
            out.differing += 1;
            out.max_abs = out.max_abs.max((a - b).abs());
            out.first.get_or_insert(index);
        }
    }
    out
}

#[test]
fn two_forwards_of_one_chunk_agree_to_the_byte() {
    let chunk = chunk();
    unsafe { std::env::set_var("INFERNO_CHUNK_TOKENS", chunk.to_string()) };
    if !shard_load_enabled() {
        eprintln!(
            "SKIP real-checkpoint test real_determinism: INFERNO_SHARD_LOAD is not 1, so no \
             forward runs and a pass would be vacuous (I-102 names this file's reason)."
        );
        return;
    }
    let directory = requested_checkpoint();
    let ids = ids_for(chunk);

    let mut plan = Session::open(&directory, chunk).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..4)
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::replica(chunk);
    let load = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    let rank = &load.ranks[0];
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &rank.copies)
        .expect("the walk and the arena agree");

    let limits = model.prefill_limits().expect("the plan answers its limits");
    let vocab = usize::try_from(limits.vocab).expect("the vocabulary fits a usize");
    eprintln!(
        "determinism: chunk {chunk}, logits window {}, vocabulary {vocab}, {} values per row",
        limits.chunk_tokens, vocab,
    );
    assert_eq!(
        chunk, limits.chunk_tokens_max,
        "the plan did not take the chunk"
    );
    assert!(ids.iter().all(|id| *id < limits.vocab));

    let band = limits.chunk_tokens;
    // The plan's own walk, not a re-derivation of the env: the shipped default
    // is a 2,048-token walk (the whole chunk only when `INFERNO_MICRO_BATCH=0`),
    // and `head_band` indexes the last walk's rows, so a wrong guess here is an
    // OutOfRange on the band rather than a wrong answer.
    let walk = limits.walk_tokens;
    assert!(walk >= band && walk <= chunk);
    eprintln!("determinism: the walk is {walk} tokens of the {chunk}-token chunk");
    let runs = match std::env::var("INFERNO_DET_RUNS") {
        Ok(text) => text.parse::<usize>().expect("INFERNO_DET_RUNS is a count"),
        Err(_) => 3,
    };
    assert!(runs >= 2, "a repeat needs two runs");
    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(runs);
    for _ in 0..runs {
        rows.push(run_once(&mut model, &ids, vocab, band, walk));
    }
    let mut worst = 0usize;
    let mut max_abs = 0.0f32;
    for left in 0..runs {
        for right in left + 1..runs {
            let moved = difference(&rows[left], &rows[right]);
            eprintln!(
                "determinism: runs {left}/{right}: {} of {} logits values differ, max |d| {:.6e}, \
                 first at {:?}",
                moved.differing, moved.values, moved.max_abs, moved.first
            );
            worst = worst.max(moved.differing);
            max_abs = max_abs.max(moved.max_abs);
        }
    }
    assert_eq!(
        0,
        worst,
        "repeated forwards of the same {} ids at chunk {chunk} differ in up to {} of {} logits \
         values (max |d| {:.6e}); a forward that reads another slab's weights is not a cache \
         miss, it is a wrong answer",
        ids.len(),
        worst,
        vocab,
        max_abs
    );
}
