//! **Is a streamed prompt the per-chunk prompt?** (Cross-chunk prefill: the
//! layer split with no per-chunk host barrier.)
//!
//! **What the barrier is.** Perfbench's four-rank scenarios call
//! `forward_four_ranks` once per chunk, and that function spawns four rank
//! threads, joins all four, and only then returns. Rank 0 therefore cannot
//! start chunk `k + 1`'s first slice until rank 3 has finished chunk `k`'s head
//! and its argmax has been downloaded, so every chunk refills a four-stage
//! conveyor from empty and the wall at chunk 16,384 is
//! `Sigma/8 + 7/8 * max + ~29 ms` with the `7/8 * max` term that fill. Removing
//! the per-chunk join - keeping one thread per rank alive across the prompt so
//! each rank's thread walks every chunk's `forward_ids` in order - lets the
//! slices continue across chunk bounds: the ring slot (`slice % depth`), the
//! `Stage.slice`/`Stage.issued` counters and the gates' publish/copied counts
//! are all monotone for the life of the process and nothing in the hop ring is
//! reset at a chunk boundary.
//!
//! **Why this has to be a test.** The ring's slot index is `slice % depth` on
//! both sides of every edge. A path that restarted a counter at a chunk
//! boundary, or that let one rank reset while a peer was still a slice ahead,
//! would read a different slice's residual through a slot whose counts still
//! look healthy - a wrong answer, not a hang. Each rank processes slices in
//! absolute order (`State.length` advances slice by slice and carries into the
//! next chunk), so its KV cache, GDN recurrence, mRoPE rows and PLE n-gram
//! history keep the causal order the single-chunk path gave them; the one way
//! the stream can be wrong is a residual that crossed into the wrong slot.
//!
//! **Two phases, one deployment, one prompt.** Both phases load the
//! `layer_split` plan, join all four ranks, reset every rank, and walk the same
//! cycled prompt of `INFERNO_STREAM_CHUNKS` full chunks. Phase 1 is the current
//! per-chunk path: four threads spawned and joined per chunk. Phase 2 is the
//! stream: one thread per rank for the whole prompt. Per chunk and per rank the
//! test compares the finiteness mask and token count; on the tail rank it
//! compares the `next_token` argmax, the `next_value` max logit's bits, and the
//! head window over the chunk's final slice (`head_band`, the last `BAND` rows
//! of the walk, every vocabulary entry as bits). A residual copied out of the
//! wrong ring slot is a different f32 value and fails the logits comparison;
//! the ring moves the same bytes into the same slot, so the streamed prompt must
//! be byte-identical to the per-chunk one.
//!
//! Behind `INFERNO_SHARD_LOAD=1` and `INFERNO_LAYER_SPLIT=1`, as
//! `real_layer_split` is: a four-rank plan, four cards and the 132 GB
//! checkpoint. `INFERNO_CHUNK_TOKENS` (default 16,384), the plan's own walk
//! (`INFERNO_MICRO_BATCH`, default 2,048, so eight slices per chunk) and
//! `INFERNO_STREAM_CHUNKS` (default 3) shape the run.

use std::path::PathBuf;

use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, ForwardReport, LoadedModel, Session};

/// The chunk both phases walk, pinned by `INFERNO_CHUNK_TOKENS`.
const DEFAULT_CHUNK: u32 = 16_384;

/// Chunks one prompt holds, pinned by `INFERNO_STREAM_CHUNKS`. Three is the
/// smallest prompt with a steady chunk: chunk 1 fills the conveyor, chunk 2 is
/// the first one that enters a full pipeline, and chunk 3 confirms it repeats.
const DEFAULT_CHUNKS: u32 = 3;

/// The prompt: the published trace's first sixteen ids, cycled.
const PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// Rows of the logits window the head writes per forward: `forward_arena`'s
/// `logits_rows`, which is what a banded head reads out.
const BAND: u32 = 66;

/// Layers the checkpoint has: the four ranks' scopes must tile this.
const LAYERS_TOTAL: u32 = 48;

/// `name` as a token count, or `default` when it is unset. A malformed value is
/// a refusal, never a silent default.
fn env_u32(name: &str, default: u32) -> u32 {
    match std::env::var(name) {
        Ok(text) => text
            .parse()
            .unwrap_or_else(|_| panic!("{name} is a token count")),
        Err(_) => default,
    }
}

fn shard_load_enabled() -> bool {
    std::env::var("INFERNO_SHARD_LOAD").is_ok_and(|value| value == "1")
}

fn layer_split_enabled() -> bool {
    std::env::var("INFERNO_LAYER_SPLIT").is_ok_and(|value| value == "1")
}

fn checkpoint() -> Option<PathBuf> {
    let directory = checkpoint_directory();
    if directory.is_none() {
        eprintln!("SKIP real-checkpoint: set INFERNO_MODEL_DIR to the checkpoint");
    }
    directory
}

/// The prompt: the trace's sixteen ids cycled to `tokens`.
fn prompt(tokens: usize) -> Vec<u32> {
    (0..tokens)
        .map(|index| PROMPT_A[index % PROMPT_A.len()])
        .collect()
}

/// One rank's model lent to one thread. `LoadedModel` owns a raw handle and is
/// not `Send`; each thread gets a **unique** borrow of one rank's model, and the
/// core re-establishes that rank's CUDA context on every call.
struct ThreadModel<'a> {
    model: &'a mut LoadedModel,
    rank: u32,
}

// SAFETY: one model per thread, one unique borrow each, and the core
// re-establishes the model's context on every entry.
unsafe impl Send for ThreadModel<'_> {}

impl ThreadModel<'_> {
    fn forward(&mut self, ids: &[u32]) -> ForwardReport {
        let rank = self.rank;
        self.model
            .forward_ids(ids)
            .unwrap_or_else(|error| panic!("rank {rank}: forward refused: {error}"))
    }

    /// One band of the head over the last forward's final activations. A method
    /// on the wrapper because a closure that touched `lent.model` directly would
    /// capture the `&mut LoadedModel` field alone, which is not `Send`.
    fn head_band(&mut self, first: u32, band: u32, out: &mut [f32]) -> Result<(), String> {
        let rank = self.rank;
        self.model
            .head_band(first, band, out)
            .map_err(|error| format!("rank {rank}: head band refused: {error}"))
    }
}

/// One phase's four-rank forward of `ids`: four threads spawned and joined.
/// This is the per-chunk path every multi-rank scenario in perfbench calls.
fn forward_on_ranks(models: &mut [LoadedModel], ids: &[u32]) -> Vec<ForwardReport> {
    assert_eq!(4, models.len());

    std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let mut lent = ThreadModel {
                    model,
                    rank: rank as u32,
                };
                scope.spawn(move || lent.forward(ids))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    })
}

/// Phase 1: the current per-chunk path. One `forward_on_ranks` per chunk, and
/// the head window read after the join - before the next chunk's forward
/// overwrites the final slice's activations it is computed from.
fn forward_chunk_by_chunk(
    models: &mut [LoadedModel],
    parts: &[&[u32]],
    window_first: u32,
    window_values: usize,
) -> (Vec<Vec<ForwardReport>>, Vec<Vec<f32>>) {
    let mut reports: Vec<Vec<ForwardReport>> = Vec::with_capacity(parts.len());
    let mut windows: Vec<Vec<f32>> = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        reports.push(forward_on_ranks(models, part));
        // **The head band is a rendezvous**: a layer split holds a quarter of
        // `lm_head` on every rank and the window is completed from the four
        // bands, so every rank calls it and the tail's is the one read.
        windows.push(head_band_on_ranks(
            models,
            window_first,
            BAND,
            window_values,
        ));
    }
    (reports, windows)
}

/// Phase 2: the streaming prefill. One thread per rank for the whole prompt,
/// each walking every chunk's `forward_ids` in order with no per-chunk join;
/// every rank reads its head window immediately after each chunk's forward, on
/// its own thread, so the window is that chunk's own final slice and the band
/// gather's rendezvous is met by all four.
fn forward_streaming(
    models: &mut [LoadedModel],
    parts: &[&[u32]],
    window_first: u32,
    window_values: usize,
) -> (Vec<Vec<ForwardReport>>, Vec<Vec<f32>>) {
    assert_eq!(4, models.len());
    let tail = models.len() - 1;

    let per_rank: Vec<(Vec<ForwardReport>, Vec<Vec<f32>>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let mut lent = ThreadModel {
                    model,
                    rank: rank as u32,
                };
                scope.spawn(move || {
                    let mut reports: Vec<ForwardReport> = Vec::with_capacity(parts.len());
                    let mut windows: Vec<Vec<f32>> = Vec::new();
                    for (index, part) in parts.iter().enumerate() {
                        reports.push(lent.forward(part));
                        // Every rank joins the band's rendezvous; only the
                        // tail's completed window is kept.
                        let mut window = vec![0f32; window_values];
                        lent.head_band(window_first, BAND, &mut window)
                            .unwrap_or_else(|error| {
                                panic!("chunk {} window: {error}", index + 1)
                            });
                        if rank == tail {
                            windows.push(window);
                        }
                    }
                    (reports, windows)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    });
    // Per rank -> per chunk, so a chunk's four reports sit beside each other as
    // the per-chunk path's `Vec<ForwardReport>` does.
    let reports: Vec<Vec<ForwardReport>> = (0..parts.len())
        .map(|index| {
            per_rank
                .iter()
                .map(|(rank_reports, _)| rank_reports[index])
                .collect()
        })
        .collect();
    let windows: Vec<Vec<f32>> = per_rank
        .into_iter()
        .nth(tail)
        .map(|(_, windows)| windows)
        .unwrap_or_default();
    (reports, windows)
}

/// One head window, read by every rank together: a layer split holds a
/// vocabulary band of `lm_head` on each rank and the window is the four bands
/// gathered, so `head_band` is a rendezvous and a single-threaded call would
/// wait for ranks that are not coming. Every rank answers the same full window;
/// the tail's is returned.
fn head_band_on_ranks(
    models: &mut [LoadedModel],
    first: u32,
    band: u32,
    window_values: usize,
) -> Vec<f32> {
    assert_eq!(4, models.len());
    let tail = models.len() - 1;

    let windows: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = models
            .iter_mut()
            .enumerate()
            .map(|(rank, model)| {
                let mut lent = ThreadModel {
                    model,
                    rank: rank as u32,
                };
                scope.spawn(move || {
                    let mut window = vec![0f32; window_values];
                    lent.head_band(first, band, &mut window)
                        .unwrap_or_else(|error| panic!("head band: {error}"));
                    window
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank thread panicked"))
            .collect()
    });
    windows
        .into_iter()
        .nth(tail)
        .expect("four ranks answered the head band")
}

/// Every f32's bits must match, and the first difference names its row and
/// column so a wrong band or a displaced residual is named rather than averaged
/// away.
fn assert_same_bytes(reference: &[f32], measured: &[f32], vocab: usize, label: &str) {
    assert_eq!(reference.len(), measured.len(), "{label}: value count");
    let mut differing: u64 = 0;
    let mut worst: f32 = 0.0;
    for (index, (left, right)) in reference.iter().zip(measured).enumerate() {
        if left.to_bits() != right.to_bits() {
            differing += 1;
            worst = worst.max((left - right).abs());
            if differing == 1 {
                eprintln!(
                    "{label}: first differs at row {} vocabulary {}: {left:e} vs {right:e}",
                    index / vocab,
                    index % vocab
                );
            }
        }
    }
    assert_eq!(
        0, differing,
        "{label}: the streamed prompt is not the per-chunk prompt \
         ({differing} values, max |d| {worst:e})"
    );
}

#[test]
fn a_streamed_prompt_is_the_per_chunk_prompt_byte_for_byte() {
    if !shard_load_enabled() {
        eprintln!("SKIP real-checkpoint: set INFERNO_SHARD_LOAD=1 to copy the checkpoint");
        return;
    }
    if !layer_split_enabled() {
        eprintln!("SKIP real-checkpoint: set INFERNO_LAYER_SPLIT=1 to join four stages");
        return;
    }
    let Some(directory) = checkpoint() else {
        return;
    };
    let chunk = env_u32("INFERNO_CHUNK_TOKENS", DEFAULT_CHUNK);
    let chunks = env_u32("INFERNO_STREAM_CHUNKS", DEFAULT_CHUNKS);
    assert!(chunk > 0, "INFERNO_CHUNK_TOKENS must be a positive chunk");
    assert!(chunks > 0, "INFERNO_STREAM_CHUNKS must be at least one");
    let context = chunk
        .checked_mul(chunks)
        .unwrap_or_else(|| panic!("chunk {chunk} x chunks {chunks} does not fit a u32"));
    let ids = prompt(usize::try_from(context).expect("the prompt length fits a usize"));

    // --- one deployment, both phases -----------------------------------------
    let mut plan = Session::open(&directory, context).expect("the checkpoint opens");
    assert_eq!(4, plan.rank_count(), "the layer split is a four-rank plan");
    let mut devices: Vec<DeviceSession> = (0..plan.rank_count())
        .map(|index| DeviceSession::open(index).expect("the device opens"))
        .collect();
    let options = LoadOptions::layer_split(context);
    assert_eq!(DenseMode::LayerSplit, options.dense_mode);
    let load = load_with(&mut plan, &directory, &options, &mut devices).expect("the load ends");
    let mut models: Vec<LoadedModel> = Vec::with_capacity(4);
    for rank in 0..4 {
        let copies = load.ranks[rank].copies.clone();
        models.push(
            LoadedModel::open(&plan, &mut devices[rank], rank as u32, &copies)
                .expect("the rank's walk and arena agree"),
        );
    }
    let limits = models[0]
        .prefill_limits()
        .expect("the plan answers its limits");
    assert_eq!(
        chunk, limits.chunk_tokens_max,
        "INFERNO_CHUNK_TOKENS must pin the chunk to {chunk}"
    );
    assert_eq!(
        context, limits.context_tokens,
        "the plan must be sized for the {context}-token prompt"
    );
    let vocab = usize::try_from(limits.vocab).expect("the vocabulary fits a usize");
    let walk = limits.walk_tokens;
    assert!(
        walk >= BAND,
        "a {walk}-token walk cannot carry the head's {BAND}-row window"
    );
    // The final slice of a full chunk is what the head window is read from:
    // `head_band` indexes the last walk's rows, so the window's first row is
    // `last_width - BAND`.
    let last_width = if chunk.is_multiple_of(walk) {
        walk
    } else {
        chunk % walk
    };
    assert!(
        last_width >= BAND,
        "a {last_width}-token final slice cannot carry the head's {BAND}-row window"
    );
    let window_first = last_width - BAND;
    let window_values = usize::try_from(BAND)
        .expect("the band fits a usize")
        .checked_mul(vocab)
        .expect("the window fits a usize");
    LoadedModel::connect_cluster(&mut models).expect("the four stages join");
    eprintln!(
        "stream identity: chunk {chunk} of {context} context tokens, {chunks} chunk(s), \
         walked in {} slice(s) of at most {walk} tokens, vocab {vocab}",
        chunk.div_ceil(walk)
    );

    let chunk_width = usize::try_from(chunk).expect("the chunk fits a usize");
    let parts: Vec<&[u32]> = ids.chunks(chunk_width).collect();
    assert_eq!(
        chunks as usize,
        parts.len(),
        "the prompt is {chunks} full chunks"
    );

    // --- phase 1: the per-chunk path (four threads joined per chunk) ---------
    for model in models.iter_mut() {
        model.reset().expect("every stage returns to its start");
    }
    let (control_reports, control_windows) =
        forward_chunk_by_chunk(&mut models, &parts, window_first, window_values);

    // --- phase 2: the stream (one thread per rank for the whole prompt) ------
    for model in models.iter_mut() {
        model.reset().expect("every stage returns to its start");
    }
    let (streamed_reports, streamed_windows) =
        forward_streaming(&mut models, &parts, window_first, window_values);

    // --- the comparison, per chunk and per rank ------------------------------
    assert_eq!(
        chunks as usize,
        control_reports.len(),
        "control report count"
    );
    assert_eq!(
        chunks as usize,
        streamed_reports.len(),
        "streamed report count"
    );
    assert_eq!(
        chunks as usize,
        control_windows.len(),
        "control window count"
    );
    assert_eq!(
        chunks as usize,
        streamed_windows.len(),
        "streamed window count"
    );
    for index in 0..chunks as usize {
        let control = &control_reports[index];
        let streamed = &streamed_reports[index];
        assert_eq!(4, control.len(), "chunk {}: control rank count", index + 1);
        assert_eq!(
            4,
            streamed.len(),
            "chunk {}: streamed rank count",
            index + 1
        );
        let layers_walked: u32 = streamed.iter().map(|report| report.layers).sum();
        assert_eq!(
            LAYERS_TOTAL,
            layers_walked,
            "chunk {}: the four stages walked {layers_walked} layers of {LAYERS_TOTAL}",
            index + 1
        );
        for (rank, (control, streamed)) in control.iter().zip(streamed.iter()).enumerate() {
            assert_eq!(
                control.layers,
                streamed.layers,
                "chunk {} rank {rank}: layer count",
                index + 1
            );
            assert_eq!(
                control.tokens,
                streamed.tokens,
                "chunk {} rank {rank}: token count",
                index + 1
            );
            assert_eq!(
                control.layer_finite,
                streamed.layer_finite,
                "chunk {} rank {rank}: finiteness mask",
                index + 1
            );
            assert_eq!(
                control.all_finite,
                streamed.all_finite,
                "chunk {} rank {rank}: all_finite",
                index + 1
            );
        }
        let tail_control = &control[3];
        let tail_streamed = &streamed[3];
        assert_eq!(
            tail_control.next_token,
            tail_streamed.next_token,
            "chunk {}: the tail rank's argmax is not the per-chunk prompt's",
            index + 1
        );
        assert_eq!(
            tail_control.next_value.to_bits(),
            tail_streamed.next_value.to_bits(),
            "chunk {}: the tail rank's max logit bits ({:e} vs {:e})",
            index + 1,
            tail_control.next_value,
            tail_streamed.next_value
        );
        assert_same_bytes(
            &control_windows[index],
            &streamed_windows[index],
            vocab,
            &format!("chunk {}: streamed logits window", index + 1),
        );
        eprintln!(
            "stream identity: chunk {} top-1 {} ({:e}), {} rows of vocab {vocab} \
             identical; control {:.3} ms tail rank, streamed {:.3} ms tail rank, \
             control wall {:.3} ms",
            index + 1,
            tail_streamed.next_token,
            tail_streamed.next_value,
            BAND,
            tail_control.elapsed_ns as f64 / 1e6,
            tail_streamed.elapsed_ns as f64 / 1e6,
            control
                .iter()
                .map(|report| report.elapsed_ns)
                .max()
                .unwrap_or(0) as f64
                / 1e6,
        );
    }

    // --- drop in the ABI's order: models, then devices, then the plan --------
    while let Some(mut model) = models.pop() {
        let _ = model.reset();
        drop(model);
    }
    drop(devices);
    drop(plan);
}
