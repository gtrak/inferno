//! **The prefix cache's identity gate** (SRV-5, `PLAN-production-server` §4
//! gate 3 and gate 6) on the real checkpoint, four ranks in the layer split.
//!
//! # What it claims
//!
//! A prefix-cached turn produces **the same ids, and the same recurrent state
//! at every position**, as the same prompt with no cache — id for id, a bug and
//! not a band. The mechanism that makes it true is D3, the identity contract:
//!
//! * every prefill ends with a chunk of exactly `prefill_tail_tokens` rows
//!   (`Append` of the prompt's last `tail` ids), so the prompt's last row is
//!   computed in the same forward form on both paths;
//! * a hit is clamped to `min(boundary, N − prefill_tail_tokens)`, so no cached
//!   block ever covers a row the tail chunk computed;
//! * the checkpoint ladder's rungs sit on the prompt's chunk boundaries
//!   (`prefix_checkpoint_tokens`), so a hit's re-prefill from a rung walks the
//!   *same* chunks the cold run walked — the state carry is the same arithmetic,
//!   not a tolerance;
//! * only prefill-computed rows are banked (a decode step's row is not
//!   bit-exact with a prefill's: `kernels/gdn.zig`'s prefill-vs-decode chain
//!   agrees to a 4e-3 tolerance).
//!
//! # The arms
//!
//! The prompt is 20,000 ids and the ladder step is 2,048, so the ladder has
//! eight rungs (2,048 … 16,384) — `INFERNO_CHECKPOINTS=8`, the core's ceiling.
//! Every arm runs on the four ranks in lockstep, records the tail's greedy ids
//! and every rank's own `state_digest` at every position:
//!
//! | arm | what it does | against |
//! |---|---|---|
//! | **A** | `model.sequence(prompt)`: the pre-cache prompt path, no pin | reported against **B** (gate 6) |
//! | **B** | cold, pinned: the head in ladder-stop chunks with a checkpoint captured at each stop, then the tail; then park every bankable block | the control |
//! | **C1/C2** | a 4,096-token prompt, cold pinned / **hit at 2,048** | each other |
//! | **D1/D2** | a 10,240-token prompt, cold pinned / **hit at 8,192** | each other |
//! | **E** | the 20,000-token prompt, **hit at 16,384** | **B** |
//! | **F1/F2** | a prompt with one token moved in block 1: cold pinned / **hit at 2,048** | each other, and **not** B |
//!
//! F is the miss rule: a mismatching block falls back to the longest common
//! prefix (block 0), never a wrong hit — and F1 must *differ* from B, or the
//! gate is comparing a prompt with itself.
//!
//! # Running it
//!
//! It maps 132 GB and copies 52 GB into four cards, so it is behind
//! `INFERNO_SHARD_LOAD=1` and `INFERNO_MODEL_DIR`. `INFERNO_CHECKPOINTS=8` is
//! set by the test itself when the caller has not, because the plan is this
//! test's to build:
//!
//! ```text
//! INFERNO_SHARD_LOAD=1 INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
//!   cargo test --release --test prefix_cache_identity -- --nocapture
//! ```

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use inferno_host::cache::block::{BlockHasher, BlockId, ModelIdentity, Span};
use inferno_host::cache::{CacheConfig, CacheShape, PrefixCache, RestorePoint, RowBytes};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, LoadedModel, Session};

/// Context the plan is sized for: the 20,000-token prompt, its 16 decode steps
/// and room to spare.
const CONTEXT_TOKENS: u32 = 24_576;

/// Tokens one cached block covers (the shipped default).
const BLOCK_TOKENS: u32 = 2_048;

/// The configured pin (`prefill_tail_tokens`). The *effective* width is
/// `min(this, the plan's chunk bound)` — the shipped plan derives a 1,024-token
/// chunk, and the tail slice is split by that bound, so 1,024 is the width the
/// prompt's last row is computed in. The gate reads the bound and uses it.
const TAIL_TOKENS: u32 = 2_048;

/// The ladder's spacing: 2,048, so the eight rungs the core can reserve land on
/// 2,048 … 16,384 and every hit boundary the gate names has a rung at it.
/// (The shipped default is 8,192; the spacing is a configuration, and this gate
/// is the one that has to name it.)
const LADDER_STEP: u32 = 2_048;

/// The checkpoint sets the gate reserves (`INFERNO_CHECKPOINTS`): the core's
/// ceiling, and exactly the eight rungs 2,048 … 16,384 need.
const CHECKPOINTS: u32 = 8;

/// The prompt's length: eight whole blocks (16,384 tokens) below the pinned
/// tail, plus a 1,568-token head remainder and the tail.
///
/// Eight blocks is what the core's checkpoint ceiling (`INFERNO_CHECKPOINTS=8`)
/// can hold a rung for at a 2,048-token ladder step, and 16,384 is the deepest
/// hit boundary this gate names.
const PROMPT_TOKENS: usize = 17_952;

/// Greedy decode steps recorded after each arm's prefill.
const STEPS: usize = 16;

/// How long a peer waits for the tail's id before refusing.
const ID_WAIT: Duration = Duration::from_secs(300);

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// The gate's prompt: 20,000 real token ids, deterministic so two runs of the
/// gate compare the same prefix.
fn prompt_ids() -> Vec<u32> {
    // A stride that is coprime with the vocabulary walks the whole table, so
    // the prompt is not a run of near-identical n-grams.
    (0..PROMPT_TOKENS)
        .map(|index| {
            let value = (index as u64).wrapping_mul(7_919) + 24_805;
            (value % 200_000) as u32
        })
        .collect()
}

/// The same prompt with its first token of block 1 moved: the longest common
/// prefix is block 0, and no later block can be a hit.
fn mismatched_ids() -> Vec<u32> {
    let mut ids = prompt_ids();
    ids[BLOCK_TOKENS as usize + 5] = ids[BLOCK_TOKENS as usize + 5].wrapping_add(1) % 200_000;
    ids
}

/// One arm's record.
#[derive(Debug, Default, Clone)]
struct ArmResult {
    /// The tail rank's greedy ids: the prompt's argmax, then one a step.
    ids: Vec<u32>,
    /// This rank's `state_digest` at each position it stood at.
    digests: Vec<(u32, u64)>,
}

impl ArmResult {
    fn digest_at(&self, position: u32) -> Option<u64> {
        self.digests
            .iter()
            .find(|(at, _)| *at == position)
            .map(|(_, digest)| *digest)
    }
}

/// One arm's script: the same on all four ranks.
#[derive(Clone, Debug)]
enum Arm {
    /// `model.sequence(prompt)`: the pre-cache prompt path, with no pin and no
    /// ladder. Gate 6's "without it" arm.
    ColdUnpinned,
    /// The engine's cold path with the cache on: the head in ladder-stop
    /// chunks with a checkpoint captured at every stop, then the tail. `export`
    /// names the blocks to park before the sequence closes.
    ColdPinned { export: Vec<Span> },
    /// The engine's hit path: open one id, import `import`, restore the rung at
    /// `restore_position`, append the gap to the tail in ladder chunks, then
    /// the tail.
    Hit {
        restore_position: u32,
        import: Vec<Span>,
    },
}

/// One named arm of the matrix.
#[derive(Clone, Debug)]
struct NamedArm {
    name: &'static str,
    prompt: Vec<u32>,
    arm: Arm,
}

/// A rank's own parked bytes: this rank's buffer of each block it exported.
type Parked = HashMap<BlockId, Vec<u8>>;

/// One block's bytes on one rank: the core's `BlockBytes::block_bytes` answer
/// for `BLOCK_TOKENS` tokens, which every span this gate parks covers.
type BlockSize = usize;

/// What one rank's thread found.
struct RankRun {
    rank: u32,
    /// Every arm's record, in the order the arms were run.
    arms: Vec<(&'static str, ArmResult)>,
    /// The prompt length each arm stood at when its first token was produced.
    failure: Option<String>,
}

/// `LoadedModel` and an open `Sequence` are `!Send` on purpose: the core's CUDA
/// context is one thread's at a time and each rank's model is driven by its own
/// thread. One model per thread, unique borrow, and the core re-establishes the
/// model's context on every call.
struct RankThread {
    model: *mut LoadedModel,
    rank: u32,
    /// The tail owns `lm_head`, so its report carries the id the next step
    /// appends; the peers are told it.
    tail: bool,
    /// This rank's `BlockBytes::block_bytes` for one whole block: the buffer a
    /// park fills, exactly.
    block_bytes: BlockSize,
    /// The effective pinned tail: `min(prefill_tail_tokens, chunk_max)`.
    tail_tokens: u32,
    outboxes: Vec<Sender<u32>>,
    inbox: Receiver<u32>,
}

// SAFETY: the wrapper is consumed by value, so the closure captures the wrapper
// rather than the `!Send` pointer inside it; one thread owns one model for the
// whole run (the same claim `host/tests/mtp_verify.rs` makes).
unsafe impl Send for RankThread {}

impl RankThread {
    /// Runs every arm in order, on this rank, and reports what it recorded.
    fn run(mut self, arms: &[NamedArm], steps: usize) -> RankRun {
        let rank = self.rank;
        let mut records: Vec<(&'static str, ArmResult)> = Vec::with_capacity(arms.len());
        let mut failure: Option<String> = None;
        // The ladder's checkpoint handles, one per reserved set: they outlive
        // the arm that captured them, which is what a later arm's restore needs.
        let mut checkpoints: Vec<Option<inferno_host::engine::loaded::Checkpoint>> = Vec::new();
        let mut parked: Parked = HashMap::new();
        for named in arms {
            // SAFETY: one thread, one model, alive for the whole run (the
            // caller keeps the `Vec<LoadedModel>` alive across the join).
            let model: &mut LoadedModel = unsafe { &mut *self.model };
            match self.run_arm(model, named, steps, &mut checkpoints, &mut parked) {
                Ok(result) => records.push((named.name, result)),
                Err(message) => {
                    failure = Some(format!("arm {}: {message}", named.name));
                    break;
                }
            }
        }
        RankRun {
            rank,
            arms: records,
            failure,
        }
    }

    /// One arm: the prefill its variant names, then `steps` greedy steps.
    fn run_arm(
        &mut self,
        model: &mut LoadedModel,
        named: &NamedArm,
        steps: usize,
        checkpoints: &mut Vec<Option<inferno_host::engine::loaded::Checkpoint>>,
        parked: &mut Parked,
    ) -> Result<ArmResult, String> {
        let rank = self.rank;
        let prompt = &named.prompt;
        let length = prompt.len() as u32;
        let tail = self.tail_tokens.min(length);
        let head_end = length - tail;
        let mut result = ArmResult::default();
        match &named.arm {
            Arm::ColdUnpinned => {
                let mut sequence = model
                    .sequence(prompt)
                    .map_err(|error| format!("rank {rank}: the plain prefill failed: {error}"))?;
                let first = sequence.open_report().next_token;
                self.decode(&mut sequence, first, steps, &mut result)?;
                sequence.close();
                Ok(result)
            }
            Arm::ColdPinned { export } => {
                // The engine's cold path with the cache on: the head in
                // ladder-stop chunks with a checkpoint captured at every stop,
                // then the tail as one chunk of exactly `tail` rows.
                let mut sequence = model
                    .sequence(&prompt[..1.max(head_end.min(LADDER_STEP) as usize)])
                    .map_err(|error| {
                        format!("rank {rank}: the head's first chunk failed: {error}")
                    })?;
                let mut last = sequence.open_report();
                if head_end > 0 {
                    let mut position = last.position;
                    if position.is_multiple_of(LADDER_STEP) {
                        capture_rung(&mut sequence, rank, position, checkpoints)?;
                    }
                    while position < head_end {
                        let stop = ((position / LADDER_STEP) + 1) * LADDER_STEP;
                        let end = stop.min(head_end);
                        last = sequence
                            .append(&prompt[position as usize..end as usize])
                            .map_err(|error| {
                                format!(
                                    "rank {rank}: the head append {position}..{end} failed: {error}"
                                )
                            })?;
                        position = end;
                        if position.is_multiple_of(LADDER_STEP) {
                            capture_rung(&mut sequence, rank, position, checkpoints)?;
                        }
                    }
                }
                if tail > 0 {
                    last = if head_end == 0 {
                        // The whole prompt is one tail chunk: the open above
                        // was it.
                        last
                    } else {
                        sequence
                            .append(&prompt[head_end as usize..])
                            .map_err(|error| {
                                format!("rank {rank}: the tail append failed: {error}")
                            })?
                    };
                }
                let first = last.next_token;
                self.decode(&mut sequence, first, steps, &mut result)?;
                // Park the bankable blocks while the rows are still in the
                // arena: this is what the engine's `bank_prompt` does.
                for span in export {
                    let mut buffer = vec![0u8; self.block_bytes];
                    sequence
                        .kv_export(span.start, span.len, &mut buffer)
                        .map_err(|error| {
                            format!(
                                "rank {rank}: the export of rows {}..{} failed: {error}",
                                span.start,
                                span.start + span.len
                            )
                        })?;
                    parked.insert(span.id, buffer);
                }
                sequence.close();
                Ok(result)
            }
            Arm::Hit {
                restore_position,
                import,
            } => {
                // The cheapest open there is: one row, and it is what makes
                // `kv_rows_valid` non-zero for the import.
                let mut sequence = model
                    .sequence(&prompt[..1])
                    .map_err(|error| format!("rank {rank}: the one-id open failed: {error}"))?;
                for span in import {
                    let Some(bytes) = parked.get(&span.id) else {
                        return Err(format!(
                            "rank {rank}: block {} was never parked on this rank",
                            span.id.hex()
                        ));
                    };
                    sequence
                        .kv_import(span.start, span.len, bytes)
                        .map_err(|error| {
                            format!(
                                "rank {rank}: the import of rows {}..{} failed: {error}",
                                span.start,
                                span.start + span.len
                            )
                        })?;
                }
                let slot = rung_slot(*restore_position);
                let handle = checkpoints
                    .get(slot)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| {
                        format!("rank {rank}: ladder slot {slot} holds no checkpoint")
                    })?;
                let report = sequence.restore_checkpoint(handle).map_err(|error| {
                    format!("rank {rank}: the restore at {restore_position} failed: {error}")
                })?;
                if report.position != *restore_position {
                    return Err(format!(
                        "rank {rank}: the restore put the sequence at {}, the ladder says {restore_position}",
                        report.position
                    ));
                }
                // The gap from the rung to the tail, in ladder-stop chunks —
                // the walk the cold arm took, from the rung on.
                let mut position = report.position;
                let mut last = None;
                while position < head_end {
                    let stop = ((position / LADDER_STEP) + 1) * LADDER_STEP;
                    let end = stop.min(head_end);
                    last = Some(
                        sequence
                            .append(&prompt[position as usize..end as usize])
                            .map_err(|error| {
                                format!(
                                    "rank {rank}: the gap append {position}..{end} failed: {error}"
                                )
                            })?,
                    );
                    position = end;
                }
                if tail > 0 {
                    last = Some(sequence.append(&prompt[head_end as usize..]).map_err(
                        |error| format!("rank {rank}: the tail append failed: {error}"),
                    )?);
                }
                let first = last
                    .ok_or_else(|| format!("rank {rank}: the hit prefilled nothing"))?
                    .next_token;
                self.decode(&mut sequence, first, steps, &mut result)?;
                sequence.close();
                Ok(result)
            }
        }
    }

    /// Records the prompt's argmax and `steps` greedy steps' ids and digests.
    fn decode(
        &mut self,
        sequence: &mut inferno_host::engine::loaded::Sequence<'_>,
        first: u32,
        steps: usize,
        result: &mut ArmResult,
    ) -> Result<(), String> {
        let rank = self.rank;
        let mut pending = if self.tail {
            for outbox in &self.outboxes {
                let _ = outbox.send(first);
            }
            first
        } else {
            self.inbox
                .recv_timeout(ID_WAIT)
                .map_err(|_| format!("rank {rank}: the tail broadcast no id"))?
        };
        result.ids.push(pending);
        result
            .digests
            .push((sequence.position(), digest(sequence, rank)?));
        while result.ids.len() <= steps {
            let report = sequence
                .step(pending)
                .map_err(|error| format!("rank {rank}: a step failed: {error}"))?;
            if report.all_finite != 1 {
                return Err(format!(
                    "rank {rank}: a step was not finite at position {}",
                    report.position
                ));
            }
            pending = if self.tail {
                for outbox in &self.outboxes {
                    let _ = outbox.send(report.next_token);
                }
                report.next_token
            } else {
                self.inbox
                    .recv_timeout(ID_WAIT)
                    .map_err(|_| format!("rank {rank}: the tail broadcast no id"))?
            };
            result.ids.push(pending);
            result
                .digests
                .push((sequence.position(), digest(sequence, rank)?));
        }
        Ok(())
    }
}

/// One rank's `state_digest`, named on failure.
fn digest(
    sequence: &mut inferno_host::engine::loaded::Sequence<'_>,
    rank: u32,
) -> Result<u64, String> {
    sequence
        .state_digest()
        .map_err(|error| format!("rank {rank}: the digest failed: {error}"))
}

/// The ladder slot a rung at `position` occupies: the gate's ladder is one rung
/// per stop in ascending order, so the slot is `position / LADDER_STEP - 1`.
fn rung_slot(position: u32) -> usize {
    (position / LADDER_STEP).saturating_sub(1) as usize
}

/// Captures a ladder rung at `position`: releases whatever the slot held, takes
/// a reserved set and captures.
fn capture_rung(
    sequence: &mut inferno_host::engine::loaded::Sequence<'_>,
    rank: u32,
    position: u32,
    checkpoints: &mut Vec<Option<inferno_host::engine::loaded::Checkpoint>>,
) -> Result<(), String> {
    let slot = rung_slot(position);
    while checkpoints.len() <= slot {
        checkpoints.push(None);
    }
    // Releasing first returns the set to the model's reserve, which is what
    // lets this capture take one: a capture never allocates.
    checkpoints[slot] = None;
    let handle = sequence
        .checkpoint()
        .map_err(|error| format!("rank {rank}: the checkpoint could not be issued: {error}"))?;
    let report = sequence
        .capture_checkpoint(&handle)
        .map_err(|error| format!("rank {rank}: the capture at {position} failed: {error}"))?;
    if report.position != position {
        return Err(format!(
            "rank {rank}: the capture landed at {}, the walk expected {position}",
            report.position
        ));
    }
    checkpoints[slot] = Some(handle);
    Ok(())
}

/// Runs every arm on the four ranks in lockstep.
fn run_arms(
    models: &mut [LoadedModel],
    arms: &[NamedArm],
    steps: usize,
    tail_tokens: u32,
) -> Vec<RankRun> {
    assert_eq!(4, models.len(), "the gate runs the four-rank layer split");
    let tail = models.len() - 1;
    let block_bytes: Vec<BlockSize> = models
        .iter_mut()
        .enumerate()
        .map(|(rank, model)| {
            let bytes = model
                .block_bytes(BLOCK_TOKENS)
                .unwrap_or_else(|error| panic!("rank {rank}: the block answer failed: {error}"))
                .block_bytes;
            usize::try_from(bytes).expect("a block fits this machine")
        })
        .collect();
    let mut pipes: Vec<(Sender<u32>, Option<Receiver<u32>>)> = (0..models.len())
        .map(|_| {
            let (sender, receiver) = channel::<u32>();
            (sender, Some(receiver))
        })
        .collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let outboxes: Vec<Sender<u32>> = pipes
                    .iter()
                    .enumerate()
                    .filter(|(peer, _)| *peer != rank)
                    .map(|(_, (sender, _))| sender.clone())
                    .collect();
                let inbox = pipes[rank].1.take().expect("one receiver per rank");
                let lent = RankThread {
                    model: model as *mut LoadedModel,
                    rank: rank as u32,
                    tail: rank == tail,
                    block_bytes: block_bytes[rank],
                    tail_tokens,
                    outboxes,
                    inbox,
                };
                scope.spawn(move || lent.run(arms, steps))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    })
}

/// The cache the arms' plans are computed from: the core's own row widths and
/// checkpoint reserve, with a payload of the core's block size per block.
///
/// Only the *bookkeeping* is needed here — which blocks are held, where the
/// rungs are, which boundary a prompt hits and from where it restores. The
/// bytes the arms import are the ones the ranks exported.
fn build_plan_cache(
    models: &mut [LoadedModel],
    identity: &ModelIdentity,
    chunk_max: u32,
    tail: u32,
) -> Result<(PrefixCache, RowBytes), String> {
    let mut per_token: Vec<u64> = Vec::new();
    let mut per_block: Vec<u64> = Vec::new();
    let mut rows_ratio: u32 = 0;
    for (rank, model) in models.iter_mut().enumerate() {
        let answer = model
            .block_bytes(BLOCK_TOKENS)
            .map_err(|error| format!("rank {rank}: the block-bytes answer failed: {error}"))?;
        per_token.push(answer.bytes_per_token);
        per_block.push(answer.block_bytes);
        rows_ratio = answer.rows_ratio;
    }
    let rows = RowBytes {
        per_token,
        per_block,
        rows_ratio,
    };
    let config = CacheConfig {
        block_tokens: BLOCK_TOKENS,
        prefill_tail_tokens: tail,
        prefix_checkpoint_tokens: LADDER_STEP,
        host_bytes: rows.total_for_block() * CHECKPOINTS as u64,
        device_bytes: 0,
    };
    let cache = PrefixCache::new(
        config,
        identity.clone(),
        CacheShape {
            rows: rows.clone(),
            chunk_tokens: chunk_max,
            context_tokens: CONTEXT_TOKENS,
            checkpoints: CHECKPOINTS,
        },
    );
    Ok((cache, rows))
}

#[test]
fn a_parked_prompt_reopens_with_the_cold_runs_ids_and_state_at_every_position() {
    if !shard_load_enabled() {
        eprintln!("SKIP: set INFERNO_SHARD_LOAD=1 to read the ~52 GB the 4 ranks copy");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    // The plan holds the checkpoint sets the ladder needs, and the plan is this
    // test's to build: `INFERNO_CHECKPOINTS` is how the core is told.
    if std::env::var("INFERNO_CHECKPOINTS").is_err() {
        // SAFETY: the test process has not started a thread yet, and nothing
        // reads the variable after the plan opens.
        unsafe { std::env::set_var("INFERNO_CHECKPOINTS", CHECKPOINTS.to_string()) };
    }

    let mut plan = Session::open(&directory, CONTEXT_TOKENS)
        .map_err(|error| format!("cannot open the checkpoint plan: {error}"))
        .expect("the plan");
    let rank_count = plan.rank_count();
    assert_eq!(4, rank_count, "the gate runs the four-rank layer split");
    let mut devices: Vec<DeviceSession> = (0..rank_count)
        .map(DeviceSession::open)
        .collect::<Result<_, _>>()
        .expect("a device session");
    let mut options = LoadOptions::replica(CONTEXT_TOKENS);
    options.dense_mode = DenseMode::LayerSplit;
    let load = load_with(&mut plan, &directory, &options, &mut devices)
        .map_err(|error| format!("the checkpoint load failed: {error}"))
        .expect("the load");
    let mut models: Vec<LoadedModel> = Vec::with_capacity(rank_count as usize);
    for rank in 0..rank_count as usize {
        let copies = load.ranks[rank].copies.clone();
        models.push(
            LoadedModel::open(&plan, &mut devices[rank], rank as u32, &copies)
                .map_err(|error| format!("rank {rank} did not bind: {error}"))
                .expect("a rank"),
        );
    }
    LoadedModel::connect_cluster(&mut models)
        .map_err(|error| format!("the four ranks did not join: {error}"))
        .expect("the join");

    // The core's own answers: the block bytes, the checkpoint reserve and the
    // chunk bound the cache's namespace carries.
    let chunk_max = models[0]
        .prefill_limits()
        .expect("the plan states its chunk bound")
        .chunk_tokens_max;
    let reserved = models[0].checkpoints().expect("the reserve is stated");
    assert_eq!(
        CHECKPOINTS, reserved,
        "the plan must hold {CHECKPOINTS} checkpoint sets: INFERNO_CHECKPOINTS was not read"
    );
    let tail = TAIL_TOKENS.min(chunk_max);
    assert!(tail > 0, "the plan states a chunk bound");
    eprintln!(
        "prefix cache identity: context {CONTEXT_TOKENS}, chunk bound {chunk_max}, \
         {reserved} checkpoint sets, block {BLOCK_TOKENS}, configured tail {TAIL_TOKENS}, \
         effective tail {tail}, ladder step {LADDER_STEP}"
    );

    let prompt = prompt_ids();
    let mismatched = mismatched_ids();
    let identity = ModelIdentity {
        path: directory.display().to_string(),
        files: load.files,
        bytes_total: load.bytes_total,
        chunk_tokens: chunk_max,
        block_tokens: BLOCK_TOKENS,
        bytes_per_token: vec![7_104; rank_count as usize],
    };
    let (mut cache, rows) =
        build_plan_cache(&mut models, &identity, chunk_max, tail).expect("the plan cache builds");
    let hasher: BlockHasher = cache.hasher("");
    let bankable = cache.bankable_tokens(PROMPT_TOKENS as u32) as usize;
    let chain: Vec<Span> = hasher.chain(&prompt[..bankable]);
    assert_eq!(
        8,
        chain.len(),
        "the prompt's bankable chain is eight whole blocks: {bankable} tokens"
    );
    assert_eq!(
        16_384, bankable,
        "the clamp keeps the bankable chain out of the pinned tail"
    );

    // Warm the bookkeeping exactly as the cold arm will: every bankable block,
    // and a rung at every ladder stop. Then the plans are the cache's own
    // answers, not the test's arithmetic.
    let mut parent = hasher.root();
    for span in &chain {
        cache
            .put_block(
                parent,
                span,
                inferno_host::cache::BlockPayload {
                    ranks: rows
                        .per_block
                        .iter()
                        .map(|size| std::sync::Arc::new(vec![0u8; *size as usize]))
                        .collect(),
                },
            )
            .expect("the gate's budget holds eight blocks");
        parent = span.id;
    }
    let mut position = LADDER_STEP;
    while position <= bankable as u32 {
        let slot = cache
            .ladder_slot_for_capture(position)
            .expect("a rung for every stop");
        cache.ladder_commit(slot, position);
        position += LADDER_STEP;
    }

    // The plans: the cache's own answer for each prompt.
    let plan_for = |cache: &mut PrefixCache, ids: &[u32]| cache.plan(ids.len() as u32, ids, "");
    // Each shorter prompt is a prefix of the 17,952-token one, so its blocks are
    // already warm: what varies between the three hit arms is the boundary.
    let short = prompt[..4_096].to_vec();
    let medium = prompt[..10_240].to_vec();
    let plan_short = plan_for(&mut cache, &short);
    let plan_medium = plan_for(&mut cache, &medium);
    let plan_long = plan_for(&mut cache, &prompt);
    let plan_mismatch = plan_for(&mut cache, &mismatched);
    assert_eq!(
        Some(RestorePoint {
            slot: 0,
            position: 2_048
        }),
        plan_short.restore,
        "a 4,096-token prompt hits block 0 and restores the rung at 2,048"
    );
    assert_eq!(2_048, plan_short.cached_tokens);
    assert_eq!(
        Some(RestorePoint {
            slot: 3,
            position: 8_192
        }),
        plan_medium.restore,
        "a 10,240-token prompt restores the rung at 8,192"
    );
    assert_eq!(4, plan_medium.import.len());
    assert_eq!(
        Some(RestorePoint {
            slot: 7,
            position: 16_384
        }),
        plan_long.restore,
        "the 20,000-token prompt hits 16,384 and restores the deepest rung"
    );
    assert_eq!(8, plan_long.import.len());
    assert_eq!(
        2_048, plan_mismatch.boundary,
        "a prompt with block 1 moved falls back to the longest common prefix"
    );
    assert_eq!(
        Some(RestorePoint {
            slot: 0,
            position: 2_048
        }),
        plan_mismatch.restore
    );

    let arms = vec![
        NamedArm {
            name: "A: cold, unpinned (the pre-cache path)",
            prompt: prompt.clone(),
            arm: Arm::ColdUnpinned,
        },
        NamedArm {
            name: "B: cold, pinned + park (the control)",
            prompt: prompt.clone(),
            arm: Arm::ColdPinned {
                export: chain.clone(),
            },
        },
        NamedArm {
            name: "C1: 4,096-token prompt, cold pinned",
            prompt: short.clone(),
            arm: Arm::ColdPinned { export: Vec::new() },
        },
        NamedArm {
            name: "C2: 4,096-token prompt, hit at 2,048",
            prompt: short.clone(),
            arm: Arm::Hit {
                restore_position: plan_short.restore.expect("a rung").position,
                import: plan_short.import.clone(),
            },
        },
        NamedArm {
            name: "D1: 10,240-token prompt, cold pinned",
            prompt: medium.clone(),
            arm: Arm::ColdPinned { export: Vec::new() },
        },
        NamedArm {
            name: "D2: 10,240-token prompt, hit at 8,192",
            prompt: medium.clone(),
            arm: Arm::Hit {
                restore_position: plan_medium.restore.expect("a rung").position,
                import: plan_medium.import.clone(),
            },
        },
        NamedArm {
            name: "E: 20,000-token prompt, hit at 16,384",
            prompt: prompt.clone(),
            arm: Arm::Hit {
                restore_position: plan_long.restore.expect("a rung").position,
                import: plan_long.import.clone(),
            },
        },
        NamedArm {
            name: "F1: mismatched prompt, cold pinned",
            prompt: mismatched.clone(),
            arm: Arm::ColdPinned { export: Vec::new() },
        },
        NamedArm {
            name: "F2: mismatched prompt, hit at 2,048",
            prompt: mismatched.clone(),
            arm: Arm::Hit {
                restore_position: plan_mismatch.restore.expect("a rung").position,
                import: plan_mismatch.import.clone(),
            },
        },
    ];

    let started = Instant::now();
    let runs = run_arms(&mut models, &arms, STEPS, tail);
    eprintln!(
        "prefix cache identity: {} arms, {STEPS} steps each, {:.1} s wall",
        arms.len(),
        started.elapsed().as_secs_f64()
    );

    let mut failures: Vec<String> = Vec::new();
    for run in &runs {
        if let Some(message) = &run.failure {
            failures.push(format!("rank {}: {message}", run.rank));
        }
    }
    // Every rank ran every arm, and the four ranks of a layer split must agree
    // on the ids: the tail's argmax is the model's, the peers were told it.
    for run in &runs {
        if run.arms.len() != arms.len() {
            failures.push(format!(
                "rank {}: ran {} of {} arms",
                run.rank,
                run.arms.len(),
                arms.len()
            ));
        }
    }
    let names: Vec<&'static str> = arms.iter().map(|arm| arm.name).collect();
    for (index, name) in names.iter().enumerate() {
        let results: Vec<Option<&ArmResult>> = runs
            .iter()
            .map(|run| run.arms.get(index).map(|(_, result)| result))
            .collect();
        let preview = |result: &ArmResult| {
            let head: Vec<u32> = result.ids.iter().take(9).copied().collect();
            head
        };
        eprintln!("--- {name}");
        for (rank, result) in results.iter().enumerate() {
            if let Some(result) = result {
                eprintln!(
                    "  rank {rank}: {} ids, {} digests, ids {:?}",
                    result.ids.len(),
                    result.digests.len(),
                    preview(result)
                );
            }
        }
        // The four ranks' id streams must be the same one model.
        for rank in 1..results.len() {
            if let (Some(first), Some(other)) = (results[0], results[rank])
                && first.ids != other.ids
            {
                failures.push(format!(
                    "{name}: rank {rank} argmaxed a different stream than rank 0: {:?} against {:?}",
                    preview(other),
                    preview(first)
                ));
            }
        }
    }

    // **The identity claims**, compared at every position on every rank.
    let arms_by_name: Vec<&'static str> = names.clone();
    let compare = |left: &str, right: &str, failures: &mut Vec<String>| {
        let left_index = arms_by_name
            .iter()
            .position(|name| *name == left)
            .expect("a named arm");
        let right_index = arms_by_name
            .iter()
            .position(|name| *name == right)
            .expect("a named arm");
        for run in &runs {
            let (Some((_, control)), Some((_, hit))) =
                (run.arms.get(left_index), run.arms.get(right_index))
            else {
                failures.push(format!(
                    "rank {}: arm {left} or {right} did not run",
                    run.rank
                ));
                continue;
            };
            if control.ids != hit.ids {
                failures.push(format!(
                    "rank {}: {right} produced ids {:?}, {left} {:?}",
                    run.rank,
                    &hit.ids[..9.min(hit.ids.len())],
                    &control.ids[..9.min(control.ids.len())]
                ));
            }
            for (position, digest) in &control.digests {
                match hit.digest_at(*position) {
                    Some(other) if other == *digest => {}
                    Some(other) => failures.push(format!(
                        "rank {}: {right} stands at digest {other:#018x} at position \
                         {position}, {left} at {digest:#018x}",
                        run.rank
                    )),
                    None => failures.push(format!(
                        "rank {}: {right} never reached position {position}",
                        run.rank
                    )),
                }
            }
        }
    };
    compare(names[1], names[6], &mut failures); // B vs E: the 16,384 hit
    compare(names[2], names[3], &mut failures); // C1 vs C2: the 2,048 hit
    compare(names[4], names[5], &mut failures); // D1 vs D2: the 8,192 hit
    compare(names[7], names[8], &mut failures); // F1 vs F2: the miss rule

    // **Gate 6's measurement**: the pinned arm against the unpinned one. The
    // two are not gated against each other — the unpinned path does not end in
    // a tail chunk, which is the whole reason D3 pins one — but the number is
    // what the identity contract costs and it is printed and reported.
    let a_index = 0;
    let b_index = 1;
    if let (Some((_, unpinned)), Some((_, pinned))) = (
        runs.first().and_then(|run| run.arms.get(a_index)),
        runs.first().and_then(|run| run.arms.get(b_index)),
    ) {
        let differing = unpinned
            .ids
            .iter()
            .zip(&pinned.ids)
            .filter(|(left, right)| left != right)
            .count();
        eprintln!(
            "pinned vs unpinned (gate 6): {differing} of {} ids differ; unpinned {:?} pinned {:?}",
            unpinned.ids.len(),
            &unpinned.ids[..9.min(unpinned.ids.len())],
            &pinned.ids[..9.min(pinned.ids.len())],
        );
    }

    // **Non-vacuity**: the mismatched prompt must not produce the original's
    // ids, or the gate is comparing a prompt with itself.
    if let (Some((_, original)), Some((_, moved))) = (
        runs.first().and_then(|run| run.arms.get(b_index)),
        runs.first().and_then(|run| run.arms.get(7)),
    ) && original.ids == moved.ids
    {
        failures.push(
            "F1 (the mismatched prompt) emitted the original prompt's ids: the miss rule is \
             not being exercised"
                .to_owned(),
        );
    }

    if !failures.is_empty() {
        for failure in &failures {
            eprintln!("FAIL: {failure}");
        }
        panic!(
            "the prefix cache identity gate failed ({} findings)",
            failures.len()
        );
    }
}
