//! The load pipeline, driven from Rust (issue I-038, pass 1b).
//!
//! What Rust owns here: the mappings (and therefore their lifetime), the order
//! the bytes are moved in, the pacing of the copy, the per-rank capacity
//! negotiation against *measured* free VRAM, the read-back verification and the
//! `pread` cross-check. What stays in Zig: every number — the placement decides
//! hot against cold, the walk decides which rows go where, and this module
//! copies what it is told into the slots it is given, because
//! `mem/placement.zig` is the kernels' own layout contract.
//!
//! No size is re-derived here. `arena_bytes`, `slot`, `file_offset` and every
//! count come off the core's records; the only arithmetic below is index
//! bookkeeping over arrays Rust was handed.
//!
//! # The two witnesses, and why there are two
//!
//! **The device witness** proves the bytes landed. For a sampled extent this
//! module asks the core for the fold over a device-to-host read-back of the
//! window, computes the same fold over its own mapping at the source offset,
//! and refuses on any difference. A short copy, a wrong slot and a stale
//! staging buffer all change one side and not the other. It is a refusal, not a
//! tolerance: a mismatch stops the load and names the extent.
//!
//! **The mapping witness** is the report's identity: the fold over each
//! extent's first, last and middle byte, in the order the walk emits the
//! extents — the same definition `weights/shard.zig` used for I-017a, so the
//! two runs are comparable numbers rather than two descriptions. The order is
//! explicitly the walk's order and not a sorted one; the order-independent
//! companion is [`extent_fingerprint`], which survives a re-ordering for PCIe
//! pacing.
//!
//! # Sampling, not 13 GB of read-back
//!
//! Every `verify_stride`-th extent's head and tail window is compared, plus the
//! last extent, which is 87 of 43,738 per rank at the shipped stride of 512 —
//! the same sampling I-017a used, which is why the count is reproducible.

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::load::ffi::{
    CopyExtent, DenseMode, DeviceSession, EXTENT_MODE_E4M3, EXTENT_MODE_HC8, EXTENT_MODE_Q8,
    EXTENT_MODE_RAW, Extent, HC8_BLOCK_ELEMENTS, LoadError, Q8_BLOCK_ELEMENTS, Session,
    q8_scale_bytes, q8_scale_region, q8_scales_per_row, quantise_rows, quantise_rows_hc8,
    quantise_rows_q8, witness_fold,
};
use crate::load::mmap::{MapError, Shards};
use crate::load::safetensors::ParsedFile;

/// Default sampling stride, in extents: every 512th one is read back.
pub const VERIFY_STRIDE: usize = 512;

/// Default window, in bytes: the head and the tail of a sampled extent.
pub const VERIFY_WINDOW: u64 = 4_096;

/// Bytes of one hc8 block scale: fp16 (`hyper_hc8.scale_bytes`).
pub const HC8_SCALE_BYTES: u64 = 2;

/// How one load is driven.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Context the plan sizes KV for. One number for the whole run, exactly as
    /// the core's placement treats it.
    pub context_tokens: u32,
    /// How the dense linears are spread. The default is the design's TP=4;
    /// `Replica` makes every non-expert tensor whole on every rank so one
    /// rank's hidden state is complete.
    pub dense_mode: DenseMode,
    /// Device index per rank, in rank order. Empty means rank `r` drives device
    /// `r`.
    pub devices: Vec<u32>,
    /// Every `verify_stride`-th extent is read back.
    pub verify_stride: usize,
    /// Bytes per compared window.
    pub verify_window: u64,
}

impl LoadOptions {
    /// The shipped defaults: the same sampling I-017a measured.
    pub fn new(context_tokens: u32) -> LoadOptions {
        LoadOptions {
            context_tokens,
            dense_mode: DenseMode::TensorParallel,
            devices: Vec::new(),
            verify_stride: VERIFY_STRIDE,
            verify_window: VERIFY_WINDOW,
        }
    }

    /// The same defaults in replica mode: one rank holds every non-expert
    /// tensor whole, so its hidden state needs no peer gather. The expert tier
    /// is unchanged.
    pub fn replica(context_tokens: u32) -> LoadOptions {
        let mut options = LoadOptions::new(context_tokens);
        options.dense_mode = DenseMode::Replica;
        options
    }

    /// The same defaults in **layer-split** mode: rank `r` owns layers
    /// `[a_r, b_r)` whole, so each rank's expert reads are local to the card
    /// that needs them and the only cross-rank traffic is the residual handoff.
    ///
    /// Step 1 (`DESIGN-layer-split.md` §8) sizes and loads this plan; the
    /// forward is step 2, so a model opened over it refuses by name
    /// (`LayerSplitForwardUnwired`) rather than walking 48 layers over an arena
    /// that holds twelve.
    pub fn layer_split(context_tokens: u32) -> LoadOptions {
        let mut options = LoadOptions::new(context_tokens);
        options.dense_mode = DenseMode::LayerSplit;
        options
    }

    /// The same defaults in expert-parallel mode: the dense linears load
    /// exactly as `replica` (no dense gather), and the routed experts are
    /// computed only by the rank that owns them and exchanged by expert id.
    ///
    /// `I-105` made this reachable and it stays **opt-in**: its combine buffer
    /// is `[num_experts][tokens][hidden]`, so the forward chunk is 59 tokens
    /// against `replica`'s 448.
    pub fn expert_parallel(context_tokens: u32) -> LoadOptions {
        let mut options = LoadOptions::new(context_tokens);
        options.dense_mode = DenseMode::ExpertParallel;
        options
    }
}

/// What one rank's load did.
#[derive(Debug, Clone)]
pub struct RankLoad {
    pub rank: u32,
    pub device_index: u32,
    /// Bytes copied into the arena.
    pub bytes: u64,
    pub extents: u64,
    pub elapsed_ns: u128,
    /// Extents whose head and tail were read back and matched bit for bit.
    pub verified: u64,
    /// One extent was also read with `pread` and matched, so the check does not
    /// depend on the mapping's own offset arithmetic.
    pub cross_checked: bool,
    /// Free device bytes measured at open, before any arena existed: the figure
    /// the plan was made against.
    pub free_at_open: u64,
    /// Free device bytes measured after the copy, so the arena's real cost is
    /// visible rather than inferred.
    pub free_after: u64,
    pub mapping_witness: u64,
    pub arena_bytes: u64,
    pub hot_slabs: u32,
    pub cold_slabs: u32,
    /// The copy instructions this rank issued, **in the walk's extent order**:
    /// `copies[i]` is the instruction for `extents[i]`.
    ///
    /// The load groups its calls by file for pacing, so this is not the order
    /// the bytes crossed in; it is the order the walk enumerated them, which is
    /// what lets the core check one position at a time that the arena holds the
    /// tensor the walk named (I-017c's bridge).
    pub copies: Vec<CopyExtent>,
}

/// The whole load: what each rank holds, and the totals the report prints.
#[derive(Debug, Clone)]
pub struct LoadReport {
    pub ranks: Vec<RankLoad>,
    pub bytes_total: u64,
    pub elapsed_ns: u128,
    pub context_tokens: u32,
    /// The dense placement the plan was built for, echoed from the options.
    pub dense_mode: DenseMode,
    pub files: usize,
}

impl LoadReport {
    /// Bytes per second across every rank, measured end to end.
    pub fn bytes_per_second(&self) -> f64 {
        let seconds = self.elapsed_ns as f64 / 1e9;
        if seconds <= 0.0 {
            return 0.0;
        }
        self.bytes_total as f64 / seconds
    }

    /// Gigabytes per second, decimal (the figure I-017a reported).
    pub fn gigabytes_per_second(&self) -> f64 {
        self.bytes_per_second() / 1e9
    }
}

/// Why a load stopped.
#[derive(Debug)]
pub enum LoadPipelineError {
    /// The core refused a call that is not a size problem.
    Core(LoadError),
    /// A shard could not be mapped, or is not the artifact the core typed.
    Map(MapError),
    /// The mappings disagree with the core's file records: a different file, or
    /// one whose header landed somewhere else.
    LayoutMismatch { name: String, what: String },
    /// The bytes on the device are not the bytes in the mapping. Stop and
    /// report: this is never a tolerance.
    WitnessMismatch {
        rank: u32,
        extent: usize,
        dst_offset: u64,
        len: u64,
        device: u64,
        host: u64,
    },
    /// A converted extent's device bytes are not what the quantiser produces
    /// for the same source rows. Never a tolerance: both sides are the same
    /// arithmetic on the same input, so a difference is a defect - a wrong
    /// slot, a short copy or a staging window reused too early.
    ConvertedMismatch {
        rank: u32,
        extent: usize,
        dst_offset: u64,
        len: u64,
        device: u64,
        quantised: u64,
    },
    /// The ranks the plan describes and the devices this machine has differ.
    RankCountMismatch { ranks: u32, devices: usize },
}

impl std::fmt::Display for LoadPipelineError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadPipelineError::Core(error) => write!(formatter, "{error}"),
            LoadPipelineError::Map(error) => write!(formatter, "{error}"),
            LoadPipelineError::LayoutMismatch { name, what } => {
                write!(formatter, "{name}: {what}")
            }
            LoadPipelineError::WitnessMismatch {
                rank,
                extent,
                dst_offset,
                len,
                device,
                host,
            } => write!(
                formatter,
                "rank {rank} extent {extent}: the device holds {device:016x} at \
                 {dst_offset}+{len}, the mapping says {host:016x}"
            ),
            LoadPipelineError::ConvertedMismatch {
                rank,
                extent,
                dst_offset,
                len,
                device,
                quantised,
            } => write!(
                formatter,
                "rank {rank} extent {extent}: the device holds {device:016x} over \
                 {dst_offset}+{len}, the quantiser produces {quantised:016x} for the \
                 same rows"
            ),
            LoadPipelineError::RankCountMismatch { ranks, devices } => write!(
                formatter,
                "the plan describes {ranks} ranks and {devices} devices were opened"
            ),
        }
    }
}

impl std::error::Error for LoadPipelineError {}

impl From<LoadError> for LoadPipelineError {
    fn from(error: LoadError) -> LoadPipelineError {
        LoadPipelineError::Core(error)
    }
}

impl From<MapError> for LoadPipelineError {
    fn from(error: MapError) -> LoadPipelineError {
        LoadPipelineError::Map(error)
    }
}

/// Maps the checkpoint, plans every rank, copies it in and proves it landed.
///
/// `session` must already be open with the same `context_tokens` the options
/// carry: the plan and the options describe one run, and two spellings of the
/// context would be two plans.
pub fn load(
    session: &mut Session,
    directory: &Path,
    options: &LoadOptions,
) -> Result<LoadReport, LoadPipelineError> {
    let mut devices = open_devices(session.rank_count(), options)?;
    load_with(session, directory, options, &mut devices)
}

/// The same load into device sessions the caller already owns, so the arena
/// outlives the copy.
///
/// `load` closes its sessions when it returns, which is right for a load whose
/// only product is the report. A caller that wants to *run* on the bytes it just
/// loaded (the real-weights forward, `host/tests/real_logits.rs`) has to keep
/// the sessions alive, so it opens them itself and hands them in here.
///
/// `session` must already be open with the same `context_tokens` the options
/// carry: the plan and the options describe one run, and two spellings of the
/// context would be two plans.
pub fn load_with(
    session: &mut Session,
    directory: &Path,
    options: &LoadOptions,
    devices: &mut [DeviceSession],
) -> Result<LoadReport, LoadPipelineError> {
    let files = session.files()?;
    let names: Vec<String> = files.iter().map(|file| file.name.clone()).collect();
    let shards = Shards::open(directory, &names)?;
    // The mapping must be the artifact the core typed. A wrong file, or one
    // taken before its download finished, fails here rather than 13 GB later.
    for (index, file) in files.iter().enumerate() {
        let shard = shards.shard(index as u32)?;
        let parsed = shard.parse()?;
        check_mapped(file, &parsed, shard.name())?;
    }

    if devices.len() != session.rank_count() as usize {
        return Err(LoadPipelineError::RankCountMismatch {
            ranks: session.rank_count(),
            devices: devices.len(),
        });
    }
    let measured: Vec<u64> = devices
        .iter()
        .map(DeviceSession::free_vram)
        .collect::<Result<Vec<u64>, LoadError>>()?;
    // The plan is the core's answer to the caller's measurement: the hot/cold
    // split and every byte count below come from it.
    session.plan(&measured, options.dense_mode)?;

    let started = Instant::now();
    let mut ranks = Vec::with_capacity(devices.len());
    for (rank, device) in devices.iter_mut().enumerate() {
        ranks.push(load_rank(
            session,
            &shards,
            device,
            rank as u32,
            measured[rank],
            options,
        )?);
    }
    let elapsed_ns = started.elapsed().as_nanos();
    let bytes_total = ranks.iter().map(|rank| rank.bytes).sum();
    Ok(LoadReport {
        ranks,
        bytes_total,
        elapsed_ns,
        context_tokens: options.context_tokens,
        dense_mode: options.dense_mode,
        files: shards.len(),
    })
}

/// One session per rank, in rank order. Empty `devices` means rank `r` drives
/// device `r`, which is the one device per rank the placement assumes.
fn open_devices(
    rank_count: u32,
    options: &LoadOptions,
) -> Result<Vec<DeviceSession>, LoadPipelineError> {
    let indices: Vec<u32> = if options.devices.is_empty() {
        (0..rank_count).collect()
    } else {
        options.devices.clone()
    };
    if indices.len() != rank_count as usize {
        return Err(LoadPipelineError::RankCountMismatch {
            ranks: rank_count,
            devices: indices.len(),
        });
    }
    let mut sessions = Vec::with_capacity(indices.len());
    for index in indices {
        sessions.push(DeviceSession::open(index)?);
    }
    Ok(sessions)
}

/// One rank: size the arena the plan asked for, copy, and verify.
fn load_rank(
    session: &Session,
    shards: &Shards,
    device: &mut DeviceSession,
    rank: u32,
    free_at_open: u64,
    options: &LoadOptions,
) -> Result<RankLoad, LoadPipelineError> {
    let record = session.rank_plan(rank)?;
    device.arena(record.arena_bytes)?;
    let extents = session.extents(rank)?;
    let started = Instant::now();
    let (bytes, copies) = copy_rank(shards, device, &extents)?;
    let elapsed_ns = started.elapsed().as_nanos();
    let witness = mapping_witness(shards, &extents)?;
    let verified = verify_rank(shards, device, &extents, options)?;
    cross_check(shards, device, &extents, options)?;
    let free_after = device.free_vram()?;
    Ok(RankLoad {
        rank,
        device_index: device.device_index(),
        bytes,
        extents: extents.len() as u64,
        elapsed_ns,
        verified,
        cross_checked: true,
        free_at_open,
        free_after,
        mapping_witness: witness,
        arena_bytes: record.arena_bytes,
        hot_slabs: record.hot_slabs,
        cold_slabs: record.cold_slabs,
        copies,
    })
}

/// Copies every extent, grouped by file, and answers the byte total plus the
/// instruction issued for each extent **in the walk's order**.
///
/// Grouping is the pacing decision Rust owns: the bytes cross as one call per
/// (rank, file) — 44 calls for 43,738 extents per rank — so the boundary stays
/// coarse, and each shard is read front to back once, which is what the
/// mapping's `MADV_SEQUENTIAL` hint asks the kernel to prefetch. The per-extent
/// list is in the order the walk emitted the extents, which is the order the
/// core's binding check reads them in.
fn copy_rank(
    shards: &Shards,
    device: &mut DeviceSession,
    extents: &[Extent],
) -> Result<(u64, Vec<CopyExtent>), LoadPipelineError> {
    let mut by_file: Vec<Vec<CopyExtent>> = vec![Vec::new(); shards.len()];
    let mut in_order: Vec<CopyExtent> = Vec::with_capacity(extents.len());
    let mapped = by_file.len();
    for extent in extents {
        let index =
            usize::try_from(extent.file_index).map_err(|_| LoadPipelineError::LayoutMismatch {
                name: String::from("extent"),
                what: String::from("file_index does not fit a usize"),
            })?;
        // One instruction per extent, carrying both lengths: the source range
        // the mapping is bounded by, and the device range the arena reserved.
        // A converted tensor's two are not equal — that difference is the
        // conversion's whole saving, and the core refuses a mismatch it cannot
        // honour rather than writing BF16 bytes into an E4M3 slot.
        let row_bytes = match extent.byte_len.checked_div(extent.rows) {
            // A zero-row extent copies nothing, so it has no row width.
            None if extent.rows == 0 => 0,
            None => {
                return Err(LoadPipelineError::LayoutMismatch {
                    name: String::from("extent"),
                    what: String::from("a row does not fit a u32"),
                });
            }
            Some(per_row) => {
                u32::try_from(per_row).map_err(|_| LoadPipelineError::LayoutMismatch {
                    name: String::from("extent"),
                    what: String::from("a row does not fit a u32"),
                })?
            }
        };
        let copy = CopyExtent {
            src_offset: extent.file_offset,
            dst_offset: extent.slot,
            len: extent.byte_len,
            dst_len: extent.slot_bytes,
            row_bytes,
            mode: extent.mode,
        };
        let ranges = by_file
            .get_mut(index)
            .ok_or_else(|| LoadPipelineError::LayoutMismatch {
                name: String::from("extent"),
                what: format!("file_index {index} past the {mapped} mapped"),
            })?;
        ranges.push(copy);
        in_order.push(copy);
    }
    let mut bytes: u64 = 0;
    for (index, ranges) in by_file.iter().enumerate() {
        if ranges.is_empty() {
            continue;
        }
        let shard = shards.shard(index as u32)?;
        device.copy(ranges, shard.bytes())?;
        bytes += ranges.iter().map(|range| range.len).sum::<u64>();
    }
    Ok((bytes, in_order))
}

/// The report's identity: the fold over each extent's first, last and middle
/// byte, in the order the walk emits them — `weights/shard.zig`'s definition.
pub fn mapping_witness(shards: &Shards, extents: &[Extent]) -> Result<u64, LoadPipelineError> {
    let mut witness: u64 = 0;
    for extent in extents {
        let bytes = shards.shard(extent.file_index)?.bytes();
        let first = usize::try_from(extent.file_offset)
            .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
        let end = extent
            .file_offset
            .checked_add(extent.byte_len)
            .ok_or(LoadPipelineError::Map(MapError::OutOfRange))?;
        if end > bytes.len() as u64 {
            return Err(LoadPipelineError::Map(MapError::OutOfRange));
        }
        let last =
            usize::try_from(end - 1).map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
        for at in [first, last, (first + last) / 2] {
            witness = witness.wrapping_mul(crate::load::WITNESS_PRIME);
            witness = witness.wrapping_add(u64::from(bytes[at]));
        }
    }
    Ok(witness)
}

/// The readable windows of one extent, head first then tail.
fn windows(extent: &Extent, options: &LoadOptions) -> [(u64, u64); 2] {
    let window = extent.byte_len.min(options.verify_window);
    let tail = extent.byte_len - window;
    [
        (extent.file_offset, extent.slot),
        (extent.file_offset + tail, extent.slot + tail),
    ]
}

/// Every `verify_stride`-th extent plus the last: read the device back and
/// compare it with the mapping.
fn verify_rank(
    shards: &Shards,
    device: &mut DeviceSession,
    extents: &[Extent],
    options: &LoadOptions,
) -> Result<u64, LoadPipelineError> {
    let stride = options.verify_stride.max(1);
    let mut compared: u64 = 0;
    let mut index: usize = 0;
    while index < extents.len() {
        compare_extent(shards, device, &extents[index], index, options)?;
        compared += 1;
        index += stride;
    }
    let last = extents.len().wrapping_sub(1);
    if extents.is_empty() || last.is_multiple_of(stride) {
        // Already compared above, or there is nothing to compare.
    } else {
        compare_extent(shards, device, &extents[last], last, options)?;
        compared += 1;
    }
    Ok(compared)
}

/// One extent's head and tail windows, device against its producer.
///
/// **A converted extent is compared too, against the quantiser.** I-090 left
/// this function returning early for `EXTENT_MODE_E4M3`, which made every
/// converted byte a blind spot: the copy was the only producer of those bytes
/// and nothing else looked at them. The comparison here is the one that means
/// something for that layout - the device's E4M3 codes and FP32 scales against
/// `dense_fp8.quantiseRow`'s output for the same source rows (`quantise_rows`,
/// the core's own quantiser), byte for byte.
pub fn compare_extent(
    shards: &Shards,
    device: &mut DeviceSession,
    extent: &Extent,
    index: usize,
    options: &LoadOptions,
) -> Result<(), LoadPipelineError> {
    if extent.mode == EXTENT_MODE_E4M3
        || extent.mode == EXTENT_MODE_Q8
        || extent.mode == EXTENT_MODE_HC8
    {
        return compare_converted_extent(shards, device, extent, index, options);
    }
    if extent.mode != EXTENT_MODE_RAW {
        return Err(LoadPipelineError::LayoutMismatch {
            name: String::from("extent"),
            what: format!("fill mode {} is not one the core copies", extent.mode),
        });
    }
    let bytes = shards.shard(extent.file_index)?.bytes();
    for (source_offset, slot) in windows(extent, options) {
        let window = extent.byte_len.min(options.verify_window);
        let start = usize::try_from(source_offset)
            .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
        let end = start
            .checked_add(
                usize::try_from(window)
                    .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?,
            )
            .ok_or(LoadPipelineError::Map(MapError::OutOfRange))?;
        let mapped = bytes
            .get(start..end)
            .ok_or(LoadPipelineError::Map(MapError::OutOfRange))?;
        let host = witness_fold(mapped);
        let landed = device.witness(slot, window)?;
        if host != landed {
            return Err(LoadPipelineError::WitnessMismatch {
                rank: device.device_index(),
                extent: index,
                dst_offset: slot,
                len: window,
                device: landed,
                host,
            });
        }
    }
    Ok(())
}

/// One converted extent's head and tail **rows**, device against quantiser.
///
/// The converted layout is the extent's E4M3 codes followed by one FP32 scale
/// per row (`dense_fp8.Resident`), so the window is a row range rather than a
/// byte range: the codes for those rows start at `slot + first_row * cols` and
/// their scales at `slot + codes_bytes + first_row * 4`. Both are compared —
/// a scale that disagrees makes every code in its row dequantise wrongly while
/// the codes themselves stay correct, which is the failure a codes-only check
/// would miss.
fn compare_converted_extent(
    shards: &Shards,
    device: &mut DeviceSession,
    extent: &Extent,
    index: usize,
    options: &LoadOptions,
) -> Result<(), LoadPipelineError> {
    if extent.rows == 0 || !extent.byte_len.is_multiple_of(extent.rows) {
        return Err(LoadPipelineError::LayoutMismatch {
            name: String::from("extent"),
            what: String::from("a converted extent has no whole row width"),
        });
    }
    let row_bytes = extent.byte_len / extent.rows;
    if row_bytes == 0 || !row_bytes.is_multiple_of(2) || row_bytes > u64::from(u32::MAX) {
        return Err(LoadPipelineError::LayoutMismatch {
            name: String::from("extent"),
            what: String::from("a converted extent's row is not a whole number of BF16 elements"),
        });
    }
    let cols = row_bytes / 2;
    let codes_bytes = extent.rows * cols;
    // One scale per output row for E4M3, one per 32 contracted elements for int8:
    // the layout is the mode's, and the offset arithmetic below reads it rather
    // than assuming the per-row spelling.
    let scales_per_row = if extent.mode == EXTENT_MODE_HC8 {
        // One fp16 scale per 32 contracted elements: the hc8 layout sizes its
        // scale region from the same block count `hyper_hc8.blocksPerRow` reads.
        if !cols.is_multiple_of(HC8_BLOCK_ELEMENTS as u64) {
            return Err(LoadPipelineError::LayoutMismatch {
                name: String::from("extent"),
                what: String::from("an hc8 extent's row is not a whole number of 32-blocks"),
            });
        }
        usize::try_from(cols / HC8_BLOCK_ELEMENTS as u64).map_err(|_| {
            LoadPipelineError::LayoutMismatch {
                name: String::from("extent"),
                what: String::from("an hc8 extent has no scale layout"),
            }
        })?
    } else if extent.mode == EXTENT_MODE_Q8 {
        // One per 32 contracted elements, or one for the whole row when the
        // fold-free layout is on: the verifier asks the one helper the producer's
        // `dense_int8.blocksPerRow` is mirrored in, so the offset below cannot
        // assume the per-block spelling either.
        if !cols.is_multiple_of(Q8_BLOCK_ELEMENTS as u64) {
            return Err(LoadPipelineError::LayoutMismatch {
                name: String::from("extent"),
                what: String::from("an int8 extent's row is not a whole number of 32-blocks"),
            });
        }
        q8_scales_per_row(cols).map_err(|_| LoadPipelineError::LayoutMismatch {
            name: String::from("extent"),
            what: String::from("an int8 extent has no scale layout"),
        })?
    } else {
        1
    };
    let scales_at = extent.slot + codes_bytes;
    // At least one row, so the check is never vacuous, and at most every row.
    let window_rows = (options.verify_window / row_bytes).clamp(1, extent.rows);
    let bytes = shards.shard(extent.file_index)?.bytes();
    for first_row in [0u64, extent.rows - window_rows] {
        let source_start = extent
            .file_offset
            .checked_add(first_row * row_bytes)
            .ok_or(LoadPipelineError::Map(MapError::OutOfRange))?;
        let start = usize::try_from(source_start)
            .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
        let span = usize::try_from(window_rows * row_bytes)
            .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
        let end = start
            .checked_add(span)
            .ok_or(LoadPipelineError::Map(MapError::OutOfRange))?;
        let source = bytes
            .get(start..end)
            .ok_or(LoadPipelineError::Map(MapError::OutOfRange))?;
        let rows =
            u32::try_from(window_rows).map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
        let row_width =
            u32::try_from(row_bytes).map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
        // A scale is compared as its own little-endian bytes, not as a float:
        // `-0.0 == 0.0` in floating point and this comparison is about bytes.
        // The width is the mode's — four for Q8_0's f32 blocks and E4M3's f32
        // row scale, two for hc8's fp16 blocks — and the running q8 layout's own
        // width (`dense_int8.scaleBytes`), two under `INFERNO_Q8_SCALES_F16`.
        let scale_width: u64 = if extent.mode == EXTENT_MODE_HC8 {
            HC8_SCALE_BYTES
        } else if extent.mode == EXTENT_MODE_Q8 {
            q8_scale_bytes() as u64
        } else {
            4
        };
        let scale_bytes: Vec<u8> = if extent.mode == EXTENT_MODE_HC8 {
            let (codes, scales) = quantise_rows_hc8(source, row_width, rows)?;
            require_equal(device, index, extent.slot + first_row * cols, &codes)?;
            scales
                .iter()
                .flat_map(|scale| scale.to_le_bytes())
                .collect()
        } else {
            let (codes, scales) = if extent.mode == EXTENT_MODE_Q8 {
                quantise_rows_q8(source, row_width, rows)?
            } else {
                quantise_rows(source, row_width, rows)?
            };
            let codes_at = extent.slot + first_row * cols;
            require_equal(device, index, codes_at, &codes)?;
            if extent.mode == EXTENT_MODE_Q8 {
                q8_scale_region(&scales)
            } else {
                scales
                    .iter()
                    .flat_map(|scale| scale.to_bits().to_le_bytes())
                    .collect()
            }
        };
        let scale_at = scales_at + first_row * scales_per_row as u64 * scale_width;
        require_equal(device, index, scale_at, &scale_bytes)?;
    }
    Ok(())
}

/// Reads `at .. at + expected.len()` back off the device and refuses if it is
/// not `expected`, byte for byte.
fn require_equal(
    device: &mut DeviceSession,
    index: usize,
    at: u64,
    expected: &[u8],
) -> Result<(), LoadPipelineError> {
    if expected.is_empty() {
        return Err(LoadPipelineError::LayoutMismatch {
            name: String::from("extent"),
            what: String::from("a converted window of zero bytes proves nothing"),
        });
    }
    let landed = device.read_back(at, expected.len() as u64)?;
    if landed.as_slice() == expected {
        return Ok(());
    }
    Err(LoadPipelineError::ConvertedMismatch {
        rank: device.device_index(),
        extent: index,
        dst_offset: at,
        len: expected.len() as u64,
        device: witness_fold(&landed),
        quantised: witness_fold(expected),
    })
}

/// One extent read from the file itself with `pread` and compared with the
/// device.
///
/// The mapping and the copy share one offset computation, so a wrong base
/// offset would agree with itself and pass the read-back above. A file read
/// does not share it: the file the core named, at the offset the core derived,
/// is what the device must hold.
///
/// **Both fill modes are covered**, which is the exclusion I-090 left here
/// removed rather than narrowed. A raw extent is compared byte for byte against
/// the file. A converted extent is compared against the *quantiser run on the
/// file's own bytes* — the same arithmetic the copy applies, from a source that
/// did not come through the mapping, so neither the offset nor the staging
/// window is shared with the copy. The middle extent is always checked, and a
/// raw extent beside it too, because the raw comparison is the one that catches
/// a wrong base offset and I-017a's baseline is stated over it.
fn cross_check(
    shards: &Shards,
    device: &mut DeviceSession,
    extents: &[Extent],
    options: &LoadOptions,
) -> Result<(), LoadPipelineError> {
    if extents.is_empty() {
        return Ok(());
    }
    let middle = extents.len() / 2;
    cross_check_extent(shards, device, &extents[middle], middle, options)?;
    if extents[middle].mode == EXTENT_MODE_RAW {
        return Ok(());
    }
    if let Some(index) = raw_extent_near(extents, middle)
        && index != middle
    {
        cross_check_extent(shards, device, &extents[index], index, options)?;
    }
    Ok(())
}

/// The nearest raw extent to `middle`, if the list has one: the control the
/// converted comparison cannot provide.
fn raw_extent_near(extents: &[Extent], middle: usize) -> Option<usize> {
    if extents.is_empty() {
        return None;
    }
    let step = |index: usize| -> Option<usize> {
        (index < extents.len())
            .then_some(index)
            .filter(|at| extents[*at].mode == EXTENT_MODE_RAW)
    };
    for offset in 0..extents.len() {
        if let Some(index) = middle.checked_sub(offset).and_then(step) {
            return Some(index);
        }
        if let Some(index) = middle.checked_add(offset).and_then(step) {
            return Some(index);
        }
    }
    None
}

/// One extent, read out of its file with `pread`, against the device.
fn cross_check_extent(
    shards: &Shards,
    device: &mut DeviceSession,
    extent: &Extent,
    index: usize,
    options: &LoadOptions,
) -> Result<(), LoadPipelineError> {
    let shard = shards.shard(extent.file_index)?;
    match extent.mode {
        EXTENT_MODE_RAW => {
            let window = extent.byte_len.min(options.verify_window);
            let mut buffer = vec![
                0u8;
                usize::try_from(window)
                    .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?
            ];
            pread_exact(&shard.path, extent.file_offset, &mut buffer)?;
            let host = witness_fold(&buffer);
            let landed = device.witness(extent.slot, window)?;
            if host != landed {
                return Err(LoadPipelineError::WitnessMismatch {
                    rank: device.device_index(),
                    extent: index,
                    dst_offset: extent.slot,
                    len: window,
                    device: landed,
                    host,
                });
            }
            Ok(())
        }
        EXTENT_MODE_E4M3 | EXTENT_MODE_Q8 | EXTENT_MODE_HC8 => {
            if extent.rows == 0 || !extent.byte_len.is_multiple_of(extent.rows) {
                return Err(LoadPipelineError::LayoutMismatch {
                    name: String::from("extent"),
                    what: String::from("a converted extent has no whole row width"),
                });
            }
            let row_bytes = extent.byte_len / extent.rows;
            let window_rows = (options.verify_window / row_bytes.max(1)).clamp(1, extent.rows);
            let cols = row_bytes / 2;
            let span = usize::try_from(window_rows * row_bytes)
                .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
            let mut source = vec![0u8; span];
            pread_exact(&shard.path, extent.file_offset, &mut source)?;
            let rows = u32::try_from(window_rows)
                .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
            let row_width = u32::try_from(row_bytes)
                .map_err(|_| LoadPipelineError::Map(MapError::OutOfRange))?;
            // The head rows: their codes open the codes region, their scales
            // open the scale region. hc8's scales are fp16, so the byte width
            // is the mode's, exactly as the sampled comparison above reads it;
            // the q8 layout's is `q8_scale_bytes` under `INFERNO_Q8_SCALES_F16`.
            let scale_bytes: Vec<u8> = if extent.mode == EXTENT_MODE_HC8 {
                let (codes, scales) = quantise_rows_hc8(&source, row_width, rows)?;
                require_equal(device, index, extent.slot, &codes)?;
                scales
                    .iter()
                    .flat_map(|scale| scale.to_le_bytes())
                    .collect()
            } else {
                let (codes, scales) = if extent.mode == EXTENT_MODE_Q8 {
                    quantise_rows_q8(&source, row_width, rows)?
                } else {
                    quantise_rows(&source, row_width, rows)?
                };
                require_equal(device, index, extent.slot, &codes)?;
                if extent.mode == EXTENT_MODE_Q8 {
                    q8_scale_region(&scales)
                } else {
                    scales
                        .iter()
                        .flat_map(|scale| scale.to_bits().to_le_bytes())
                        .collect()
                }
            };
            require_equal(
                device,
                index,
                extent.slot + extent.rows * cols,
                &scale_bytes,
            )?;
            Ok(())
        }
        other => Err(LoadPipelineError::LayoutMismatch {
            name: String::from("extent"),
            what: format!("fill mode {other} is not one the core copies"),
        }),
    }
}

/// Reads exactly `into.len()` bytes at `offset` out of the file, bypassing the
/// mapping.
pub fn pread_exact(path: &Path, offset: u64, into: &mut [u8]) -> Result<(), MapError> {
    use std::os::unix::io::AsRawFd;
    let file = std::fs::File::open(path)?;
    let descriptor = file.as_raw_fd();
    let mut filled: usize = 0;
    while filled < into.len() {
        let at = offset + filled as u64;
        let remaining = into.len() - filled;
        // SAFETY: `descriptor` is open for the call and the buffer is
        // `remaining` bytes long.
        let read = unsafe {
            libc::pread(
                descriptor,
                into[filled..].as_mut_ptr().cast(),
                remaining,
                libc::off_t::try_from(at).map_err(|_| {
                    MapError::NotTheCheckpoint(String::from("an offset past off_t"))
                })?,
            )
        };
        if read < 0 {
            return Err(MapError::Io(std::io::Error::last_os_error()));
        }
        if read == 0 {
            return Err(MapError::NotTheCheckpoint(format!(
                "{} ends before {offset}+{}",
                path.display(),
                into.len()
            )));
        }
        filled += read as usize;
    }
    Ok(())
}

/// The mapping must be the artifact the core typed: same length, same header
/// extent. Anything else is a different file than the plan describes.
fn check_mapped(
    file: &crate::load::LoadFile,
    parsed: &ParsedFile,
    name: &str,
) -> Result<(), LoadPipelineError> {
    if parsed.file_len != file.file_bytes {
        return Err(LoadPipelineError::LayoutMismatch {
            name: name.to_owned(),
            what: format!(
                "{} mapped bytes, {} recorded",
                parsed.file_len, file.file_bytes
            ),
        });
    }
    if parsed.data_start != file.data_start {
        return Err(LoadPipelineError::LayoutMismatch {
            name: name.to_owned(),
            what: format!(
                "data starts at {}, recorded at {}",
                parsed.data_start, file.data_start
            ),
        });
    }
    if !file.data_complete {
        return Err(LoadPipelineError::LayoutMismatch {
            name: name.to_owned(),
            what: String::from("the header says the data section is incomplete"),
        });
    }
    Ok(())
}

/// The checkpoint's directory from `INFERNO_MODEL_DIR`, or `None` when it names
/// none. There is no default path: a 132 GB artifact is named by whoever asks.
pub fn checkpoint_directory() -> Option<PathBuf> {
    let directory = PathBuf::from(std::env::var("INFERNO_MODEL_DIR").ok()?);
    if directory.join("model.safetensors.index.json").is_file() {
        Some(directory)
    } else {
        None
    }
}
