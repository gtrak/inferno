//! The loaded path's sequence: one token per step over the real checkpoint
//! (issue I-045).
//!
//! `engine::handles::Sequence` drives the committed tiny fixture through a
//! handle table the core owns. This type is the same contract over the real
//! weights: [`LoadedModel::sequence`] resets the model's caches, prefills the
//! prompt through the one forward, and returns a [`Sequence`] that owns the KV
//! rows `[0, p)`, the Gated DeltaNet recurrence, the mRoPE position and `p`.
//! [`Sequence::step`] appends one token at `p`, attends over `[0, p]`, and
//! returns the logits of that row — a chunk of one, not a second chain.
//!
//! **Ownership is the type.** A sequence borrows the model for `'m`, so a
//! model-level forward, reset or `Drop` cannot run while it is live (those
//! methods take `&mut self`). The core refuses the same shapes by code
//! (`sequence_open`, `model_closed`, `stale_sequence`) because the C ABI cannot
//! rely on Rust's borrow checker; here they are unreachable.
//!
//! **`!Send` and `!Sync`.** The core's CUDA context is one thread's at a time
//! and the sequence drives it. The raw handle makes both auto-traits absent, so
//! moving a sequence across a thread is a compile error rather than a race the
//! core may or may not catch:
//!
//! ```compile_fail
//! use inferno_host::engine::loaded::Sequence;
//! fn require_send<T: Send>() {}
//! require_send::<Sequence<'static>>(); // error[E0277]: `*mut inferno_loaded_sequence` cannot be sent
//! ```
//!
//! ```compile_fail
//! use inferno_host::engine::loaded::Sequence;
//! fn require_sync<T: Sync>() {}
//! require_sync::<Sequence<'static>>(); // error[E0277]: `*mut inferno_loaded_sequence` cannot be shared
//! ```
//!
//! **`Drop` closes.** Every open handle is closed on the way out, and `close`
//! consumes `self`, so a closed sequence is not in scope to step:
//!
//! ```compile_fail
//! use inferno_host::engine::loaded::Sequence;
//! use inferno_host::load::LoadedModel;
//! fn close_then_step(model: &mut LoadedModel) {
//!     let mut sequence: Sequence<'_> = model.sequence(&[1]).expect("open");
//!     sequence.close();
//!     let _ = sequence.step(1); // error[E0382]: use of moved value
//! }
//! ```

use std::marker::PhantomData;
use std::mem::size_of_val;

use crate::load::ffi::{check, inferno_loaded_model};
use crate::load::{LoadError, LoadedModel};

/// An open loaded sequence, owned by the core. Opaque: Rust only holds the
/// pointer and passes it back.
#[repr(C)]
#[allow(non_camel_case_types)]
pub struct inferno_loaded_sequence {
    _private: [u8; 0],
}

/// A block checkpoint's handle, owned by the core. Opaque, as the sequence
/// handle is: Rust holds the pointer and passes it back.
#[repr(C)]
#[allow(non_camel_case_types)]
pub struct inferno_loaded_checkpoint {
    _private: [u8; 0],
}

/// What opening a sequence did. The mirror of `SequenceOpenReport` in
/// `core/src/model/loaded.zig`.
///
/// `position` is the number of KV rows the sequence owns (`[0, position)`), and
/// `next_token` is the device's argmax of the prompt's last row — the first
/// token a greedy loop would append.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OpenReport {
    /// Wall time the prompt's prefill took, over every chunk.
    pub elapsed_ns: u64,
    /// Bit `i` set when layer `i`'s residual was entirely finite.
    pub layer_finite: u64,
    /// Prompt ids prefilled.
    pub tokens: u32,
    /// Forwards the prompt needed: `ceil(tokens / chunk_tokens)`.
    pub chunks: u32,
    /// The prompt's length: the sequence's first free KV row.
    pub position: u32,
    /// The argmax of the prompt's last logits row.
    pub next_token: u32,
    /// 1 when every layer this rank walked stayed finite in every chunk (the
    /// rank's own scope mask: on a layer split that is its 14/12/10/12 layers).
    pub all_finite: u32,
    /// That argmax's logit value.
    pub next_value: f32,
}

/// What one step did. The mirror of `SequenceStepReport` in
/// `core/src/model/loaded.zig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepReport {
    /// Wall time of the one-token forward.
    pub elapsed_ns: u64,
    /// Bit `i` set when layer `i`'s residual was entirely finite.
    pub layer_finite: u64,
    /// The absolute position the token was appended at; the logits are its row.
    pub position: u32,
    /// `position + 1`: the next token's row.
    pub next_position: u32,
    /// The device's argmax of the row, not a host re-reduction.
    pub next_token: u32,
    /// 1 when every layer stayed finite.
    pub all_finite: u32,
    /// That argmax's logit value.
    pub next_value: f32,
    /// Explicit padding, so the record is the core's size exactly.
    pub padding: u32,
    /// Slabs the tier fetched for this step, the bytes they moved, the host
    /// assembly inside their wall time, and the MoE laps that time sits in.
    pub cold_fetches: u32,
    /// Explicit padding after `cold_fetches`.
    pub padding2: u32,
    pub cold_fetch_ns: u64,
    pub cold_fetch_bytes: u64,
    pub assemble_ns: u64,
    pub moe_ns: u64,
    /// Device time the fetch pipeline was in flight, the part of it the compute
    /// stream waited for, and the difference (fetch hidden behind compute).
    pub fetch_span_ns: u64,
    pub fetch_exposed_ns: u64,
    pub fetch_overlapped_ns: u64,
}

/// What one **verify** forward did: `rows` ids (1..=`k + 1`: 2..5 in a round,
/// 1 for the re-append of a rejected round) were appended at `position`, and
/// the target's own greedy id for each of those rows is the `out_tokens` array
/// the call fills. The mirror of
/// `SequenceVerifyReport` in `core/src/model/loaded.zig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VerifyReport {
    /// Wall time of the `k + 1`-row forward.
    pub elapsed_ns: u64,
    /// Bit `i` set when layer `i`'s residual was entirely finite.
    pub layer_finite: u64,
    /// The absolute position the first row was appended at.
    pub position: u32,
    /// `position + rows`: the next token's row.
    pub next_position: u32,
    /// Rows verified; the caller's id array holds this many.
    pub rows: u32,
    /// 1 when every layer stayed finite.
    pub all_finite: u32,
    /// The argmax of the first row, which the id array also holds.
    pub next_token: u32,
    /// That argmax's logit value.
    pub next_value: f32,
    /// Slabs the tier fetched for this forward and the host assembly inside
    /// their wall time, as a step's report carries them.
    pub cold_fetches: u32,
    /// Explicit padding after `cold_fetches`.
    pub padding: u32,
    pub cold_fetch_ns: u64,
    pub cold_fetch_bytes: u64,
    pub assemble_ns: u64,
    pub moe_ns: u64,
    pub fetch_span_ns: u64,
    pub fetch_exposed_ns: u64,
    pub fetch_overlapped_ns: u64,
}

/// What one block of parked KV costs on this rank, and the granularity the
/// export/import pair accepts. The mirror of `BlockBytes` in
/// `core/src/model/loaded.zig`.
///
/// **The core's answer, never Rust's arithmetic**: a 2,048-token block is
/// 13.9 MiB a rank and 55.5 MiB across the four ranks at 7,104 B a token a rank
/// (KV 6,144 + indexer 960). The mRoPE cos/sin tables are a function of position
/// and are not stored.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockBytes {
    /// Tokens the block covers: the value the caller asked.
    pub block_tokens: u32,
    /// `indexer_compress_ratio`: `first` and `count` of an export or import are
    /// multiples of it, because a pooled indexer row covers that many tokens.
    pub rows_ratio: u32,
    /// Bytes one token's KV + indexer rows hold on this rank.
    pub bytes_per_token: u64,
    /// `block_tokens * bytes_per_token`.
    pub block_bytes: u64,
    /// Indexed layers this rank's export covers, in ascending layer order.
    pub indexed_layers: u32,
    /// Explicit padding, so the record is the core's size exactly.
    pub padding: u32,
}

/// What a block checkpoint's capture or restore did. The mirror of
/// `checkpoint.Report` in `core/src/model/checkpoint.zig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckpointReport {
    /// The checkpoint's logical position: the KV rows its state assumes. On a
    /// capture it is where the checkpoint was taken, on a restore it is where
    /// the sequence now stands.
    pub position: u32,
    /// Explicit padding, so the record is the core's size exactly.
    pub padding: u32,
    /// Bytes one checkpoint's shadows occupy on this rank: the GDN recurrence
    /// and the PLE conv ring at this model's layer scope.
    pub bytes: u64,
}

/// What one **draft** step did. One draft step is a collective command: the
/// rank that holds the module (the tail of a layer split) runs the module's
/// arithmetic, then every rank runs the banded head's rendezvous over its
/// sample row, and only the reduced id crosses to the host. The mirror of
/// `SequenceDraftReport` in `core/src/model/loaded.zig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DraftReport {
    /// Wall time of this rank's whole draft step: module (tail only) + band.
    pub elapsed_ns: u64,
    /// The tail's module pass; zero on a rank that holds no module.
    pub draft_ns: u64,
    /// The band rendezvous: the sample row pulled to every rank, four band
    /// argmaxes and the reduce.
    pub band_ns: u64,
    /// The reduced greedy id of the draft's sample row, the same on every rank.
    pub next_token: u32,
    /// The draft KV row this step wrote.
    pub position: u32,
    /// `position + 1`: the next draft step's row.
    pub next_position: u32,
    /// The probability of `next_token` under the draft head's own distribution:
    /// the drafter's stated chance for this draft position, the signal the
    /// window policy prices a draft by. Zero on a module-only advance step.
    pub next_prob: f32,
}

unsafe extern "C" {
    fn inferno_model_sequence_draft_seed_loaded(
        sequence: *mut inferno_loaded_sequence,
        hidden_row: u32,
        draft_position: u32,
    ) -> i32;
    fn inferno_model_sequence_draft_loaded(
        sequence: *mut inferno_loaded_sequence,
        token: u32,
        out_token: *mut u32,
        out_logits: *mut f32,
        capacity: u64,
        report: *mut DraftReport,
    ) -> i32;
    fn inferno_model_sequence_draft_advance_loaded(
        sequence: *mut inferno_loaded_sequence,
        token: u32,
        report: *mut DraftReport,
    ) -> i32;
    fn inferno_model_sequence_verify_loaded(
        sequence: *mut inferno_loaded_sequence,
        ids: *const u32,
        count: u32,
        out_tokens: *mut u32,
        out_logits: *mut f32,
        capacity: u64,
        report: *mut VerifyReport,
    ) -> i32;
    fn inferno_model_sequence_restore_row_loaded(
        sequence: *mut inferno_loaded_sequence,
        row: u32,
    ) -> i32;
    fn inferno_model_sequence_digest_loaded(
        sequence: *mut inferno_loaded_sequence,
        out: *mut u64,
    ) -> i32;
    fn inferno_model_sequence_open_loaded(
        model: *mut inferno_loaded_model,
        ids: *const u32,
        count: u32,
        out_logits: *mut f32,
        capacity: u64,
        report: *mut OpenReport,
        out: *mut *mut inferno_loaded_sequence,
    ) -> i32;
    fn inferno_model_sequence_step_loaded(
        sequence: *mut inferno_loaded_sequence,
        token: u32,
        out_logits: *mut f32,
        capacity: u64,
        report: *mut StepReport,
    ) -> i32;
    fn inferno_model_sequence_close_loaded(sequence: *mut inferno_loaded_sequence) -> i32;
    fn inferno_model_sequence_append_loaded(
        sequence: *mut inferno_loaded_sequence,
        ids: *const u32,
        count: u32,
        out_logits: *mut f32,
        capacity: u64,
        report: *mut OpenReport,
    ) -> i32;
    fn inferno_model_sequence_checkpoint_create_loaded(
        sequence: *mut inferno_loaded_sequence,
        out: *mut *mut inferno_loaded_checkpoint,
    ) -> i32;
    fn inferno_model_sequence_checkpoint_capture_loaded(
        checkpoint: *mut inferno_loaded_checkpoint,
        sequence: *mut inferno_loaded_sequence,
        report: *mut CheckpointReport,
    ) -> i32;
    fn inferno_model_sequence_checkpoint_restore_loaded(
        checkpoint: *mut inferno_loaded_checkpoint,
        sequence: *mut inferno_loaded_sequence,
        report: *mut CheckpointReport,
    ) -> i32;
    fn inferno_model_sequence_checkpoint_release_loaded(
        checkpoint: *mut inferno_loaded_checkpoint,
    ) -> i32;
    fn inferno_model_sequence_kv_export_loaded(
        sequence: *mut inferno_loaded_sequence,
        first: u32,
        count: u32,
        host: *mut u8,
        capacity: u64,
    ) -> i32;
    fn inferno_model_sequence_kv_import_loaded(
        sequence: *mut inferno_loaded_sequence,
        first: u32,
        count: u32,
        host: *const u8,
        capacity: u64,
    ) -> i32;
    fn inferno_model_block_bytes_loaded(
        model: *mut inferno_loaded_model,
        block_tokens: u32,
        out: *mut BlockBytes,
    ) -> i32;
    fn inferno_model_checkpoints_loaded(model: *mut inferno_loaded_model, out: *mut u32) -> i32;
}

impl LoadedModel {
    /// Opens a sequence over this model: resets the caches, prefills `ids`
    /// through the one forward (one chunk per the plan's token bound), and
    /// returns the sequence with the logits of the prompt's last position.
    ///
    /// The prompt's logits are copied into the sequence (`vocab` f32), because
    /// they are the first sampling row and a step overwrites the scratch they
    /// live in. `id` rows are refused by the core with [`LoadError::OutOfRange`]
    /// and an empty prompt with [`LoadError::EmptyPrompt`].
    pub fn sequence(&mut self, ids: &[u32]) -> Result<Sequence<'_>, LoadError> {
        let vocab =
            usize::try_from(self.prefill_limits()?.vocab).map_err(|_| LoadError::OutOfRange)?;
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let mut prompt_logits = vec![0.0f32; vocab];
        let mut report = OpenReport::default();
        let mut handle: *mut inferno_loaded_sequence = std::ptr::null_mut();
        // SAFETY: the model handle is live (`self` is borrowed mutably and no
        // sequence can exist yet: the borrow checker is the policy, the core
        // refuses a second one by code), `ids` holds `count` ids,
        // `prompt_logits` holds `vocab` writable floats, and both out-parameters
        // are valid for the call.
        check(unsafe {
            inferno_model_sequence_open_loaded(
                self.raw(),
                ids.as_ptr(),
                count,
                prompt_logits.as_mut_ptr(),
                u64::try_from(size_of_val(prompt_logits.as_slice()))
                    .map_err(|_| LoadError::OutOfRange)?,
                &mut report,
                &mut handle,
            )
        })?;
        if handle.is_null() {
            return Err(LoadError::Refused);
        }
        Ok(Sequence {
            raw: handle,
            open: report,
            position: report.position,
            prompt_logits,
            verify_start: report.position,
            model: PhantomData,
        })
    }

    /// What one block of KV + indexer rows costs on this rank, and the
    /// granularity an export or import of it accepts.
    ///
    /// **The core's answer.** Rust must not re-derive a size: the shipped
    /// 14/12/10/12 split answers 7,104 B a token a rank (KV 6,144 + indexer
    /// 960), so a 2,048-token block is 13.9 MiB here and 55.5 MiB across four
    /// ranks. The mRoPE cos/sin tables are a function of position and are not
    /// stored.
    pub fn block_bytes(&self, block_tokens: u32) -> Result<BlockBytes, LoadError> {
        let mut bytes = BlockBytes::default();
        // SAFETY: the model handle is live (`&self`), and `bytes` is a valid
        // out-parameter of the core's own record size (pinned by
        // `load/abi_generated.rs`).
        check(unsafe { inferno_model_block_bytes_loaded(self.raw(), block_tokens, &mut bytes) })?;
        Ok(bytes)
    }

    /// How many block-checkpoint shadow sets this deployment reserved
    /// (`INFERNO_CHECKPOINTS` through the plan): the most
    /// [`Sequence::checkpoint`] handles this model can issue at once, and the
    /// length the prefix cache's checkpoint ladder may be. Zero is a deployment
    /// that reserved none, where every `checkpoint` call answers
    /// [`LoadError::CheckpointUnavailable`].
    pub fn checkpoints(&self) -> Result<u32, LoadError> {
        let mut count = 0u32;
        // SAFETY: as `block_bytes`: the handle is live and `count` is a valid
        // out-parameter.
        check(unsafe { inferno_model_checkpoints_loaded(self.raw(), &mut count) })?;
        Ok(count)
    }
}

/// One verify forward's answer: the target's greedy id for each verified
/// position, the rows' logits when they were asked for (`rows[i]` is row `i`'s
/// whole vector; empty when the caller asked for ids alone) and the core's
/// report.
#[derive(Debug, Clone, Default)]
pub struct VerifyAnswer {
    pub ids: Vec<u32>,
    pub rows: Vec<Vec<f32>>,
    pub report: VerifyReport,
}

/// A loaded sequence: the model's KV rows `[0, p)`, its GDN recurrence, its
/// mRoPE position and `p`, all owned until `close` or `Drop`.
///
/// The methods take `&mut self` and `close` consumes `self`, so a closed
/// sequence is not in scope to step; a step that fails inside the graph
/// invalidates the core's handle, and the next call reports
/// [`LoadError::StaleSequence`] (the core's own rule: a retry could replay a
/// token the caches already hold).
pub struct Sequence<'m> {
    raw: *mut inferno_loaded_sequence,
    /// What the open did: the prompt's length, chunk count, argmax and
    /// finiteness mask. `position` shadows one field because it moves with
    /// every step.
    open: OpenReport,
    /// The next free KV row, mirrored from the core's `p` so `position()` reads
    /// it without a call.
    position: u32,
    /// The prompt's last logits row: the first sampling row.
    prompt_logits: Vec<f32>,
    /// The position the last `verify` started at: `restore_row(row)` leaves the
    /// sequence at `verify_start + row + 1`.
    verify_start: u32,
    model: PhantomData<&'m mut LoadedModel>,
}

impl Sequence<'_> {
    /// What the open did: prompt tokens, chunks, the prompt's argmax and the
    /// per-layer finiteness mask.
    pub fn open_report(&self) -> OpenReport {
        self.open
    }

    /// The next free KV row: every row below it belongs to this sequence.
    pub fn position(&self) -> u32 {
        self.position
    }

    /// The logits of the prompt's last position, copied when the sequence
    /// opened. A step overwrites the device scratch they came from, not this.
    pub fn prompt_logits(&self) -> &[f32] {
        &self.prompt_logits
    }

    /// Appends `token` at `position`, attends over `[0, position]`, and returns
    /// the row's argmax and metadata. The logits stay on the device; use
    /// [`Self::step_logits`] when the caller needs the whole row.
    pub fn step(&mut self, token: u32) -> Result<StepReport, LoadError> {
        self.forward(token, std::ptr::null_mut(), 0)
    }

    /// Appends `token` at `position` and copies the logits of that row into
    /// `out` (`vocab` floats). A short buffer is refused by the core with
    /// [`LoadError::OutOfRange`], never truncated.
    pub fn step_logits(&mut self, token: u32, out: &mut [f32]) -> Result<StepReport, LoadError> {
        let capacity = u64::try_from(size_of_val(out)).map_err(|_| LoadError::OutOfRange)?;
        self.forward(token, out.as_mut_ptr(), capacity)
    }

    /// One step, with the two shapes the ABI has: a null logits buffer or a
    /// sized one. One implementation, so the argmax cannot come from a
    /// different pass than the logits.
    fn forward(
        &mut self,
        token: u32,
        out_logits: *mut f32,
        capacity: u64,
    ) -> Result<StepReport, LoadError> {
        let mut report = StepReport::default();
        // SAFETY: the handle is live (only `close`/`Drop` clear it, and both
        // take `self`), and when `out_logits` is non-null `capacity` is the
        // byte length of the buffer the caller passed to `step_logits`.
        check(unsafe {
            inferno_model_sequence_step_loaded(self.raw, token, out_logits, capacity, &mut report)
        })?;
        self.position = report.next_position;
        Ok(report)
    }

    /// Verifies `ids` (`1`..=`k + 1`: 2..5 in a round, 1 for the re-append of
    /// a rejected round) in **one** forward and returns the target's own greedy
    /// id for each row.
    ///
    /// The verify half of a speculative round. The accept rule that turns the
    /// ids and the drafts into the round's output is
    /// [`crate::engine::speculate::Round::accept`]; a rejection is undone with
    /// [`Self::restore`] and the accepted rows re-appended.
    pub fn verify(&mut self, ids: &[u32]) -> Result<(Vec<u32>, VerifyReport), LoadError> {
        let (rows, _, report) = self.verify_rows_flat(ids, false)?;
        Ok((rows, report))
    }

    /// The sampled round's verify: the same one forward and the same ids, plus
    /// the **whole logits vector of every verified row** — the target
    /// distributions `p` a sampled accept rule is written over
    /// (`crate::engine::sampled`).
    ///
    /// The core gathers each verified row across the four vocabulary bands
    /// (every rank takes part in the exchange) and the tail rank — the one
    /// whose copy the host reads — downloads it; a peer's rows are empty, and
    /// the engine never reads them.
    pub fn verify_logits(&mut self, ids: &[u32]) -> Result<VerifyAnswer, LoadError> {
        let (rows, flat, report) = self.verify_rows_flat(ids, true)?;
        let vocab = self.prompt_logits.len();
        assert_eq!(flat.len(), ids.len() * vocab);
        let logits: Vec<Vec<f32>> = flat.chunks(vocab).map(<[f32]>::to_vec).collect();
        assert_eq!(logits.len(), ids.len());
        Ok(VerifyAnswer {
            ids: rows,
            rows: logits,
            report,
        })
    }

    /// One verify forward (`ids` rows) and, when `gather` is set, the rows'
    /// logits as one flat `ids.len() * vocab` buffer (empty when `gather` is
    /// clear): the ids, the buffer and the report.
    fn verify_rows_flat(
        &mut self,
        ids: &[u32],
        gather: bool,
    ) -> Result<(Vec<u32>, Vec<f32>, VerifyReport), LoadError> {
        let vocab = self.prompt_logits.len();
        let mut rows = vec![0u32; ids.len()];
        let mut logits = if gather {
            vec![0.0f32; ids.len() * vocab]
        } else {
            Vec::new()
        };
        let mut report = VerifyReport::default();
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        let start = self.position;
        // SAFETY: the handle is live (`&mut self`), `ids` holds `count` ids,
        // `rows` holds `count` writable words and, when `gather` is set,
        // `logits` holds `count * vocab` writable floats whose byte length is
        // `capacity`; a null `logits` pointer with capacity 0 asks for no row.
        check(unsafe {
            inferno_model_sequence_verify_loaded(
                self.raw,
                ids.as_ptr(),
                count,
                rows.as_mut_ptr(),
                if gather {
                    logits.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if gather {
                    u64::try_from(size_of_val(logits.as_slice()))
                        .map_err(|_| LoadError::OutOfRange)?
                } else {
                    0
                },
                &mut report,
            )
        })?;
        self.position = report.next_position;
        self.verify_start = start;
        Ok((rows, logits, report))
    }

    /// Points the draft module at row `hidden_row` of this rank's
    /// `state.hyper` from the last forward and puts its KV cursor one row
    /// before the sequence's position. Only the rank that holds the module
    /// acts; the call is a no-op on the others.
    pub fn seed_draft(&mut self, hidden_row: u32, draft_position: u32) -> Result<(), LoadError> {
        check(unsafe {
            inferno_model_sequence_draft_seed_loaded(self.raw, hidden_row, draft_position)
        })?;
        Ok(())
    }

    /// One MTP draft step: the module's arithmetic on the tail and the
    /// four-rank band rendezvous over its sample row. Every rank calls it with
    /// the same `token` and every rank receives the same reduced id.
    pub fn draft_step(&mut self, token: u32) -> Result<(u32, DraftReport), LoadError> {
        let (id, _, report) = self.draft_step_rows(token, false)?;
        Ok((id, report))
    }

    /// One draft step that also hands back the drafter's **sample row**
    /// (`vocab` floats): the proposal distribution `q` of a sampled round.
    pub fn draft_step_logits(
        &mut self,
        token: u32,
    ) -> Result<(u32, Vec<f32>, DraftReport), LoadError> {
        self.draft_step_rows(token, true)
    }

    /// One draft step with the two shapes the ABI has: a null row buffer or a
    /// sized one. The row is the tail rank's — a peer's stays zeroed, because
    /// the four ranks hold the same gathered bytes.
    fn draft_step_rows(
        &mut self,
        token: u32,
        gather: bool,
    ) -> Result<(u32, Vec<f32>, DraftReport), LoadError> {
        let mut id = 0u32;
        let mut logits = if gather {
            vec![0.0f32; self.prompt_logits.len()]
        } else {
            Vec::new()
        };
        let mut report = DraftReport::default();
        // SAFETY: the handle is live (`&mut self`), the core writes the id and
        // the report through the pointers it is handed, and when `gather` is
        // set `logits` holds `vocab` writable floats whose byte length is
        // `capacity`; a null pointer with capacity 0 asks for no row.
        check(unsafe {
            inferno_model_sequence_draft_loaded(
                self.raw,
                token,
                &mut id,
                if gather {
                    logits.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if gather {
                    u64::try_from(size_of_val(logits.as_slice()))
                        .map_err(|_| LoadError::OutOfRange)?
                } else {
                    0
                },
                &mut report,
            )
        })?;
        Ok((id, logits, report))
    }

    /// One draft step's **module pass alone**: the chain's hidden advances, the
    /// final mixer and sample cast are skipped (no sample row is written), and
    /// the banded head's rendezvous is skipped; no id comes back
    /// (`report.next_token == 0`, `report.band_ns == 0`).
    ///
    /// A round's first step is this call. Its id would predict the `pending`
    /// token the round already holds, so the band would buy nothing — and the
    /// chain cannot batch it with a later step's, because draft `i + 1` takes
    /// draft `i`'s id as its token.
    pub fn draft_advance(&mut self, token: u32) -> Result<DraftReport, LoadError> {
        let mut report = DraftReport::default();
        // SAFETY: the handle is live (`&mut self`) and the core writes the
        // report through the pointer it is handed.
        check(unsafe {
            inferno_model_sequence_draft_advance_loaded(self.raw, token, &mut report)
        })?;
        Ok(report)
    }

    /// Restores the sequence to the state after row `row` of the last verify
    /// (the reject-free rollback): the per-row points the verify captured
    /// replace the recurrence, the conv rings and the n-gram stream, and the
    /// position becomes the verify's start plus `row + 1`. No forward runs —
    /// ~0.2 ms of device copies against the 20-39 ms a re-append costs.
    pub fn restore_row(&mut self, row: u32) -> Result<(), LoadError> {
        check(unsafe { inferno_model_sequence_restore_row_loaded(self.raw, row) })?;
        // The core's position is the verify's start + row + 1; the sequence's
        // own copy moves with it (`verify` recorded where the rows started).
        self.position = self.verify_start + row + 1;
        Ok(())
    }

    /// The rollback gate's instrument: a 64-bit digest of the recurrent state
    /// and the logical position. Not a hot path: it copies to the host.
    pub fn state_digest(&mut self) -> Result<u64, LoadError> {
        let mut digest = 0u64;
        check(unsafe { inferno_model_sequence_digest_loaded(self.raw, &mut digest) })?;
        Ok(digest)
    }

    /// Appends `ids` at `position`, in chunks of the plan's token bound, and
    /// returns the report of the last row (its argmax and metadata).
    ///
    /// **The prefix cache's tail re-prefill.** A hit restores the deepest
    /// checkpoint at or below its boundary and re-prefills the tail from it;
    /// the cold path's prompt prefill and this are one loop in the core, so a
    /// restored-then-appended suffix is the code the cold run executed.
    pub fn append(&mut self, ids: &[u32]) -> Result<OpenReport, LoadError> {
        self.append_rows(ids, std::ptr::null_mut(), 0)
    }

    /// The same, copying the logits of the last appended row into `out`
    /// (`vocab` floats; a short buffer is refused by the core, never truncated).
    pub fn append_logits(&mut self, ids: &[u32], out: &mut [f32]) -> Result<OpenReport, LoadError> {
        let capacity = u64::try_from(size_of_val(out)).map_err(|_| LoadError::OutOfRange)?;
        self.append_rows(ids, out.as_mut_ptr(), capacity)
    }

    /// One append, with the two shapes the ABI has: a null logits buffer or a
    /// sized one.
    fn append_rows(
        &mut self,
        ids: &[u32],
        out_logits: *mut f32,
        capacity: u64,
    ) -> Result<OpenReport, LoadError> {
        let mut report = OpenReport::default();
        let count = u32::try_from(ids.len()).map_err(|_| LoadError::OutOfRange)?;
        // SAFETY: the handle is live (`&mut self`), `ids` holds `count` ids, and
        // when `out_logits` is non-null `capacity` is the byte length of the
        // buffer the caller passed to `append_logits`.
        check(unsafe {
            inferno_model_sequence_append_loaded(
                self.raw,
                ids.as_ptr(),
                count,
                out_logits,
                capacity,
                &mut report,
            )
        })?;
        self.position = report.position;
        Ok(report)
    }

    /// Issues a block checkpoint for this sequence: takes one of the shadow sets
    /// the plan reserved (`INFERNO_CHECKPOINTS`) and returns the handle that owns
    /// it until it is released or dropped.
    ///
    /// Allocates no device memory — the reserve was taken at sequence open,
    /// before the prompt's forward opened the expert tier — so it cannot fail
    /// for room. It fails with [`LoadError::CheckpointUnavailable`] when the
    /// deployment reserved none or every reserved set is already issued.
    pub fn checkpoint(&mut self) -> Result<Checkpoint, LoadError> {
        let mut raw: *mut inferno_loaded_checkpoint = std::ptr::null_mut();
        // SAFETY: the handle is live (`&mut self`) and `raw` is a valid
        // out-parameter the core writes only on success.
        check(unsafe { inferno_model_sequence_checkpoint_create_loaded(self.raw, &mut raw) })?;
        if raw.is_null() {
            return Err(LoadError::Refused);
        }
        Ok(Checkpoint { raw })
    }

    /// Captures this sequence's recurrent state into `checkpoint`: the Gated
    /// DeltaNet recurrence of every linear layer this rank owns, the PLE conv
    /// ring, the n-gram stream and the logical position. **Not** the KV rows —
    /// those are position-addressed and are [`Self::kv_export`]'s.
    pub fn capture_checkpoint(
        &mut self,
        checkpoint: &Checkpoint,
    ) -> Result<CheckpointReport, LoadError> {
        let mut report = CheckpointReport::default();
        // SAFETY: both handles are live (`&mut self`, `&Checkpoint`), and the
        // core refuses a checkpoint issued by another model by code.
        check(unsafe {
            inferno_model_sequence_checkpoint_capture_loaded(checkpoint.raw, self.raw, &mut report)
        })?;
        Ok(report)
    }

    /// Restores `checkpoint` into this sequence and rewinds its position to the
    /// captured one (`report.position`).
    ///
    /// **Import first, then restore.** The rows below the rewind point must be
    /// this sequence's own or imported; a restore past the rows the sequence has
    /// written or imported is refused with [`LoadError::KvRowsNotValid`]. The
    /// rows a diverged run wrote past the point stay in the arena and are unread
    /// until the ordinary append overwrites them.
    pub fn restore_checkpoint(
        &mut self,
        checkpoint: &Checkpoint,
    ) -> Result<CheckpointReport, LoadError> {
        let mut report = CheckpointReport::default();
        // SAFETY: as `capture_checkpoint`: both handles are live and the core refuses a
        // model mismatch by code.
        check(unsafe {
            inferno_model_sequence_checkpoint_restore_loaded(checkpoint.raw, self.raw, &mut report)
        })?;
        self.position = report.position;
        Ok(report)
    }

    /// Copies rows `[first, first+count)` of every indexed layer's `key`,
    /// `value`, `index_keys` and `index_pooled` on this rank into `host`: the
    /// parked KV block, bit for bit.
    ///
    /// `host.len()` must be **exactly** [`BlockBytes::block_bytes`] for a whole
    /// block (the core refuses a short or long buffer rather than truncating),
    /// and `first`/`count` must be multiples of [`BlockBytes::rows_ratio`]. The
    /// rows must be this sequence's own prefix (`first + count <= position`).
    pub fn kv_export(&mut self, first: u32, count: u32, host: &mut [u8]) -> Result<(), LoadError> {
        let capacity = u64::try_from(host.len()).map_err(|_| LoadError::OutOfRange)?;
        // SAFETY: the handle is live (`&mut self`) and `host` is `capacity`
        // writable bytes the core fills exactly once.
        check(unsafe {
            inferno_model_sequence_kv_export_loaded(
                self.raw,
                first,
                count,
                host.as_mut_ptr(),
                capacity,
            )
        })
    }

    /// The mirror of [`Self::kv_export`]: writes `host`'s bytes into rows
    /// `[first, first+count)` of every indexed layer's caches on this rank.
    ///
    /// **The import must be contiguous with the rows already valid**: `first`
    /// may not be past them, so an import extends a prefix and never leaves a
    /// hole the next forward would read ([`LoadError::KvRowsNotValid`]).
    pub fn kv_import(&mut self, first: u32, count: u32, host: &[u8]) -> Result<(), LoadError> {
        let capacity = u64::try_from(host.len()).map_err(|_| LoadError::OutOfRange)?;
        // SAFETY: the handle is live (`&mut self`) and `host` is `capacity`
        // readable bytes the core copies into its own device rows.
        check(unsafe {
            inferno_model_sequence_kv_import_loaded(self.raw, first, count, host.as_ptr(), capacity)
        })
    }

    /// Closes the sequence and returns the model to its start-of-sequence
    /// state. Consumes `self`, so it cannot be stepped afterwards.
    pub fn close(mut self) {
        self.release();
    }

    /// Calls the core's close once; `Drop` and `close` both land here.
    fn release(&mut self) {
        let raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        if raw.is_null() {
            // Already closed: nothing to do.
        } else {
            // SAFETY: `raw` came from `inferno_model_sequence_open_loaded` and
            // is closed exactly once. A close that fails inside the graph still
            // invalidated the handle in the core, so dropping the code here
            // loses no retry.
            unsafe { inferno_model_sequence_close_loaded(raw) };
        }
    }
}

impl Drop for Sequence<'_> {
    fn drop(&mut self) {
        self.release();
    }
}

/// A block checkpoint: a handle to one shadow set reserved on the model that
/// issued it (`core/src/model/checkpoint.zig`).
///
/// **What it captures**: the Gated DeltaNet recurrence of every linear layer
/// this rank owns, the PLE conv ring, the n-gram stream and the logical
/// position — never the KV rows, which are position-addressed and are
/// [`Sequence::kv_export`]'s. A restore rewinds the sequence to that position;
/// the caller then re-prefills the tail with [`Sequence::append`].
///
/// **It outlives the sequence that captured it** — that is what a prefix cache
/// needs — and it does so without borrowing the model, so the next
/// [`LoadedModel::sequence`] call is allowed while a cache still holds the
/// previous turn's checkpoint. What a lifetime would have bought is the core's
/// handle table: a checkpoint whose model has closed answers a code, a handle
/// restored into another model's sequence is refused, and dropping a stale
/// handle frees nothing. `!Send`/`!Sync` by the raw pointer, as [`Sequence`] is.
///
/// **The shadows come from the model's reserve** (`INFERNO_CHECKPOINTS`, paid
/// for in the plan as room beside the arena), not from a fresh allocation: the
/// expert tier took every free byte at open, so a late allocation is the
/// `driver_out_of_memory` W6-MTP1 §4.3 paid for. `release`/`Drop` returns the
/// set to the reserve for the next capture; the model's close frees it.
pub struct Checkpoint {
    raw: *mut inferno_loaded_checkpoint,
}

impl Checkpoint {
    /// Releases the checkpoint: its shadow set returns to the model's reserve
    /// and the handle stops resolving. Consumes `self`, so a released
    /// checkpoint is not in scope to restore from.
    pub fn release(mut self) {
        self.release_inner();
    }

    /// Calls the core's release once; `Drop` and `release` both land here.
    fn release_inner(&mut self) {
        let raw = std::mem::replace(&mut self.raw, std::ptr::null_mut());
        if raw.is_null() {
            // Already released: nothing to do.
        } else {
            // SAFETY: `raw` came from `inferno_model_sequence_checkpoint_create_loaded`
            // and is released exactly once. A handle whose model has closed is
            // orphaned in the core and its release frees nothing.
            unsafe { inferno_model_sequence_checkpoint_release_loaded(raw) };
        }
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        self.release_inner();
    }
}

// The sequence ABI's Rust-side pins (I-079 part 2): the three sequence calls'
// `extern "C"` signatures, generated from the Zig exports by `zig build abi`.
// Included rather than written as a module because the pins must see the
// private `extern "C"` items they pin.
include!("loaded_abi_generated.rs");
