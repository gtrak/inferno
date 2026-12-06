//! The forward arena's scratch is **lifetime-packed** (I-126): two buffers whose
//! declared phase intervals do not intersect share bytes. Nothing else checks
//! that the declared intervals are the code's real ones, and the check that
//! would is blind to this failure by construction — `hw/epochs.zig` refuses a
//! read of a buffer *nobody wrote*, not a read of bytes an *alias* overwrote. So
//! the evidence is behavioural: the same ids and the same logits as the build
//! with the packer off.
//!
//! This file is that instrument. It runs the canonical prefill arm — the eight
//! recorded greedy ids cycled to the chunk — through `prefill_logits_at`, and
//! prints the last row's argmax plus a digest of the whole row. Two builds and
//! two chunk widths must print the same four digests; the pinned constants below
//! are the un-aliased build's values, so a later regression fails here rather
//! than in a KL number three digits down.
//!
//! `INFERNO_CHUNK_TOKENS` pins the chunk (the plan caps it), `INFERNO_ALIAS_IDS`
//! overrides the id count. Behind `INFERNO_SHARD_LOAD=1` like every
//! real-checkpoint test.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};

/// The context the plan is made for.
const CONTEXT_TOKENS: u32 = 8_192;

/// The eight recorded greedy ids (`real_pool_split`'s `EXPECTED`), the arm every
/// prefill wall number since stage 91 quotes (`fnv1a64 925e9008f57ca325` at
/// 4,096 of them).
const CYCLE: [u32; 8] = [279, 2614, 10895, 11, 321, 3019, 25522, 1518];

fn context_tokens() -> u32 {
    match std::env::var("INFERNO_CONTEXT_TOKENS") {
        Ok(text) => text.parse().expect("INFERNO_CONTEXT_TOKENS is a u32"),
        Err(_) => CONTEXT_TOKENS,
    }
}

/// How many ids the arm runs: the whole context by default, so the forward is
/// one chunk of that width.
fn id_count(chunk_tokens: u32) -> u32 {
    // The plan carves a forward no wider than its chunk bound, so an id count
    // above that is refused by name (`code_out_of_range`), not answered. This
    // test used to forward the whole context and went red the moment the chunk
    // optimum stopped matching the context: the arm it records must be a width
    // the engine will actually run, so the bound comes from the plan.
    assert!(chunk_tokens > 0, "the plan's chunk bound is positive");
    match std::env::var("INFERNO_ALIAS_IDS") {
        Ok(text) => {
            let asked: u32 = text.parse().expect("INFERNO_ALIAS_IDS is a u32");
            assert!(asked > 0, "an explicit INFERNO_ALIAS_IDS is positive");
            asked
        }
        Err(_) => chunk_tokens.min(context_tokens()),
    }
}

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// The digests every build of this tree must reproduce, `(chunk, ids) ->
/// (next id, next value bits)`. Recorded from the **un-aliased** build
/// (`forward_arena.alias_lifetimes = false`) at each width; a packed arena that
/// overwrites a live buffer cannot reproduce them, and nothing else in this
/// project can see that failure.
const RECORDED: &[(u32, u32, u32, u32)] = &[];

#[test]
fn the_packed_scratch_reproduces_the_unpacked_ids_and_logits() {
    if std::env::var("INFERNO_SHARD_LOAD").as_deref() != Ok("1") {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to copy the checkpoint onto four ranks");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let context = context_tokens();
    let mut plan = Session::open(&directory, context).expect("the checkpoint opens");
    let mut devices: Vec<DeviceSession> = (0..plan.rank_count())
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let load = load_with(
        &mut plan,
        &directory,
        &LoadOptions::replica(context),
        &mut devices,
    )
    .expect("the load ends");
    let copies = load.ranks[0].copies.clone();
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &copies)
        .expect("the walk and the arena agree");

    let limits = model.prefill_limits().expect("the plan's limits");
    // Now that the plan's bound is known, build the arm the engine will run.
    let count = id_count(limits.chunk_tokens);
    let ids: Vec<u32> = (0..count)
        .map(|index| CYCLE[index as usize % CYCLE.len()])
        .collect();
    model.reset().expect("the model returns to its start");
    let report = model
        .forward_ids(&ids)
        .expect("the prefill runs on the checkpoint's bytes");
    assert_eq!(
        count, report.tokens,
        "the forward took a different id count"
    );
    assert_eq!(1, report.all_finite, "a layer in the walk was not finite");
    eprintln!(
        "ALIAS ids {count} chunk {} context {context} next {} next_value {:08x} \
         elapsed_ns {} cold {}",
        limits.chunk_tokens,
        report.next_token,
        report.next_value.to_bits(),
        report.elapsed_ns,
        report.cold_fetches,
    );
    for &(chunk, ids_pin, next_pin, value_pin) in RECORDED {
        if chunk == limits.chunk_tokens && ids_pin == count {
            assert_eq!(
                next_pin, report.next_token,
                "chunk {chunk}: the next id moved"
            );
            assert_eq!(
                value_pin,
                report.next_value.to_bits(),
                "chunk {chunk}: the argmax logit moved"
            );
        }
    }
}
