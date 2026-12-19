//! `perfbench`: the measurement harness's command line (I-047).
//!
//! It drives one named scenario through the host's public loaded-model ABI,
//! takes `--samples N` (default six), and reports the median, p10 and p90 only
//! when the environment fingerprint held and the watchdog did not fire. The
//! harness itself lives in `inferno_host::perf`; this binary only parses flags
//! and builds the scenario.
//!
//! The scenario is real-checkpoint work. Both `INFERNO_MODEL_DIR` and
//! `INFERNO_SHARD_LOAD=1` are required, exactly as in the other real commands,
//! so a mistyped invocation cannot map 132 GB by accident:
//!
//! ```text
//! INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
//!     cargo run --release -p inferno-host --bin perfbench -- \
//!     --scenario forward --samples 6
//! ```
//!
//! The named scenarios are the public loaded-model calls:
//!
//! * `forward` — one `LoadedModel::forward_ids` over `--ids`: a prefill.
//! * `decode` — `--steps` sequence steps over the same prompt: a decode burst.
//! * `moe` — one `LoadedModel::run_moe` for `--layer`.
//! * `layer` — one `LoadedModel::run_layer_total` for `--layer`.
//! * `stream` — a long prompt walked chunk by chunk with no per-chunk rank
//!   join: the cross-chunk pipeline, measured per chunk.
//!
//! Each sample resets the model first, outside the timer, so a sample is one
//! independent call rather than the continuation of the previous one.
//!
//! # The VRAM cap follows the plan
//!
//! `--vram-cap-gib` defaults to nothing: the run's cap is the plan's own budget
//! for the device it drives plus `PLAN_VRAM_ALLOWANCE` for the driver residency
//! the budget never saw. A literal cannot be right for every chunk — the plan
//! fills the card, and 15.5 GiB killed every 448-token run for using 16.6 GB
//! (I-082) — so an explicit `--vram-cap-gib` below the plan is now a refusal
//! with both numbers in the ledger, not a kill inside the first sample.
//!
//! # The efficiency panel
//!
//! Alongside the timing, `perfbench` opens the efficiency meter
//! (`inferno_host::perf::efficiency`): a 10 Hz NVML sampler for power, SM/memory
//! utilisation, clocks, pstate and throttle reasons, plus the GPU's cumulative
//! energy counter and the CPU package counter read at each sample's window
//! bounds. Every scenario brackets its own stopwatch with the meter, so the
//! window is the timed region and not the reset around it. The panel is printed
//! as median [p10, p90] over the samples and written into the ledger line.
//!
//! A column the box cannot answer is `n/a`, never a refusal: the block names
//! its absent columns on one line above the numbers, and the run's exit status
//! is decided by the wall and the harness's guards alone. After kernel 7.0.0-48
//! made RAPL's `energy_uj` root-only, every arm's CPU and total energy columns
//! went absent while the wall was measured in full; that must never again cost
//! a run or need an operator `chmod` to read our own result.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DenseMode, DeviceSession, ForwardReport, LoadedModel, Session};
use inferno_host::perf::efficiency::{EfficiencySampler, MIN_SAMPLE_INTERVAL, NvmlSource};
use inferno_host::perf::ledger;
use inferno_host::perf::local::LocalEnvironment;
use inferno_host::perf::summary::Spread;
use inferno_host::perf::{
    DEFAULT_VRAM_CAP_BYTES, EXIT_NOT_REPORTED, EfficiencySummary, Harness, MemoryCaps, Outcome,
    PerfPaths, RunConfig, SampleFacts, SampleMeter, SampleSource,
};

/// One expert slab's image bytes (the checkpoint's twelve records), the unit
/// every fetch number in this lane is quoted per. It is the copy baseline's
/// transfer size for the same reason: like compared with like.
const SLAB_BYTES: u64 = 2_768_384;

/// How long a four-rank decode rank waits for the id its next step appends.
/// The core's own stage rendezvous refuses a peer that never publishes at 30 s,
/// so a live burst never reaches this; a deadlock must cost minutes, not a hang.
const DECODE_TOKEN_WAIT: Duration = Duration::from_secs(120);

/// How long a rank waits for the burst's start gate after its prompt prefill.
/// The gate opens as soon as all four ranks have opened their sequences.
const DECODE_START_WAIT: Duration = Duration::from_secs(600);

/// The published trace's first sixteen ids, the prompt the real decode tests
/// use. Keeping the scenario's input fixed is what makes two runs comparable.
const DEFAULT_IDS: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// The deployment a run measures, spelled on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DenseModeArg {
    /// Every non-expert tensor whole on rank 0: one model, one forward.
    Replica,
    /// `lm_head` and the GDN `out_proj` split over four ranks.
    Tp4,
    /// Each rank owns 12 layers whole - their dense tensors, all 512 experts
    /// and their state - and only the residual crosses, over P2P.
    LayerSplit,
}

impl DenseModeArg {
    fn mode(self) -> DenseMode {
        match self {
            DenseModeArg::Replica => DenseMode::Replica,
            DenseModeArg::Tp4 => DenseMode::TensorParallel,
            DenseModeArg::LayerSplit => DenseMode::LayerSplit,
        }
    }

    /// Ranks one sample drives: a split needs all four in flight at once,
    /// because its rendezvous (the dense gather's or the residual handoff's)
    /// waits for them.
    fn ranks(self) -> usize {
        match self {
            DenseModeArg::Replica => 1,
            DenseModeArg::Tp4 | DenseModeArg::LayerSplit => 4,
        }
    }
}

/// The public entry points the harness can time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Scenario {
    /// One whole forward over `--ids`: a prefill chunk when `--ids` is long.
    Forward,
    /// `--steps` sequence steps over the same prompt: decode.
    Decode,
    /// One routed MoE block for `--layer`.
    Moe,
    /// One composed decoder layer for `--layer`.
    Layer,
    /// The transport control: one slab of pure host-to-device copy on one
    /// stream and on four, no checkpoint and no engine. It is the rate the
    /// fetch numbers are divided by.
    Copy,
    /// **The long-prompt curve**: the ids cycled to `--prompt-tokens`, fed one
    /// chunk at a time from an empty context, timed and printed **per chunk**
    /// with the average over the prompt. Every other scenario times one chunk at
    /// one context; the pipeline's fill is `(stages-1)/n_slices` of the slowest
    /// stage, so a single isolated chunk is 40 % fill by construction and a
    /// prompt of fourteen chunks is not - the two are not the same measurement
    /// and only one of them is what a long prefill costs.
    Curve,
    /// **The streaming prefill**: the ids cycled to `--prompt-tokens` and walked
    /// one plan chunk at a time **back to back**, with one thread per rank kept
    /// alive across the whole prompt instead of four threads spawned and joined
    /// per chunk. Every other multi-rank scenario joins the ranks at each chunk
    /// boundary, which drains the layer split's conveyor and makes each chunk
    /// pay the pipeline fill; this one is the same `forward_ids` calls without
    /// that join, so the slices continue across chunk bounds and the steady
    /// per-chunk wall is the slowest rank's own slices.
    Stream,
    /// **Prefill beside decode**: the concurrency question's feasible in-engine
    /// arm. Each sample runs a decode burst on `--ids`, then a chunked prefill of
    /// `--ids-b` cycled to `--prompt-tokens` tokens on the same four ranks, then
    /// the decode burst again, and prints the tier's own per-step lines for all
    /// three phases.
    ///
    /// The engine holds one sequence per rank (`loaded.zig`'s `sequence_open`),
    /// so a second session cannot be *live* beside the first; what can be
    /// measured is the **tier's** response. The fetch pool is the model's, not
    /// the sequence's, and a reset does not clear it, so the burst before the
    /// prefill is the warm control and the burst after it is the arm: a 16 k
    /// prefill selects nearly every expert of every layer and so replaces the
    /// pool's contents, which is what a continuous batch would pay every time a
    /// chunk of another session is admitted.
    DecodeAfterPrefill,
}

impl Scenario {
    fn as_str(self) -> &'static str {
        match self {
            Scenario::Forward => "forward",
            Scenario::Decode => "decode",
            Scenario::Moe => "moe",
            Scenario::Layer => "layer",
            Scenario::Copy => "copy",
            Scenario::Curve => "curve",
            Scenario::Stream => "stream",
            Scenario::DecodeAfterPrefill => "decode-after-prefill",
        }
    }
}

/// The command line.
#[derive(Debug, Parser)]
#[command(
    name = "perfbench",
    about = "Median/p10/p90 of one named scenario, with a fingerprint, watchdog and ledger"
)]
struct Cli {
    /// The named scenario to time.
    #[arg(long, value_enum, default_value_t = Scenario::Forward)]
    scenario: Scenario,
    /// Timed samples; the harness refuses fewer than six.
    #[arg(long, default_value_t = 6, value_name = "N")]
    samples: usize,
    /// Warm-up passes before the before-fingerprint. Not recorded.
    #[arg(long, default_value_t = 1, value_name = "N")]
    warmup: usize,
    /// Layer for `moe` and `layer`.
    #[arg(long, default_value_t = 0)]
    layer: u32,
    /// Sequence steps one `decode` sample covers. A single step is shorter than
    /// the 10 Hz sampler's period, so a decode sample is a burst.
    #[arg(long, default_value_t = 16, value_name = "N")]
    steps: u32,
    /// Interval between the efficiency sampler's cheap reads, milliseconds.
    #[arg(long, default_value_t = 100, value_name = "MS")]
    sample_ms: u64,
    /// Rank to drive (rank r drives device r). With `--dense-mode tp4` or
    /// `layer-split` the run drives **all four** ranks and only rank 0 may be
    /// named.
    #[arg(long, default_value_t = 0)]
    rank: u32,
    /// How the model is spread: `replica` (every non-expert tensor whole on
    /// rank 0, one model, the shipped default), `tp4` (`lm_head` and each
    /// layer's GDN `out_proj` row-split over four ranks, completed per layer by
    /// the dense gather), or `layer-split` (each rank owns 12 layers whole and
    /// the residual crosses between stages over P2P). A split sample is one
    /// forward on four threads and its wall is the slowest rank's.
    #[arg(long, value_enum, default_value_t = DenseModeArg::Replica)]
    dense_mode: DenseModeArg,
    /// Context the plan is sized for.
    #[arg(long, default_value_t = 4096, value_name = "N")]
    context: u32,
    /// Where the ids came from, for the ledger's study field. Filled by `run`
    /// after the ids are resolved; not a command-line argument.
    #[arg(skip)]
    study_source: String,
    /// Token ids for the scenario, comma separated. Defaults to the published
    /// trace's first sixteen.
    #[arg(long, value_delimiter = ',', value_name = "ID,ID,...")]
    ids: Vec<u32>,
    /// Prompt length for `--scenario curve` and `--scenario stream`: the
    /// measured ids are cycled to this many tokens and walked one chunk at a
    /// time from an empty context, the whole prompt timed chunk by chunk. The
    /// curve joins the ranks at each chunk boundary and the stream does not.
    /// For `--scenario decode-after-prefill` it is the length of the prefill
    /// that runs between the two decode bursts. Ignored by every other scenario.
    #[arg(long, default_value_t = 0, value_name = "N")]
    prompt_tokens: u32,
    /// The **other** session's ids for `--scenario decode-after-prefill`,
    /// comma separated: cycled to `--prompt-tokens` and prefilled between the
    /// two decode bursts of `--ids`. Required by that scenario, ignored by the
    /// rest.
    #[arg(long, value_delimiter = ',', value_name = "ID,ID,...")]
    ids_b: Vec<u32>,
    /// Tokens prefilled **untimed** before the timed `forward`, so the measured
    /// chunk runs at a nonzero `past`. The prefix is the id list cycled to this
    /// length and prefilled in the plan's own chunks; it is setup, like the
    /// decode scenario's prompt prefill, and stays outside the timer. The
    /// attention batch is exact only while `past + rows <= 2051` without a union
    /// gather, so this is how the union path is reached at all.
    #[arg(long, default_value_t = 0, value_name = "N")]
    past_tokens: u32,
    /// RSS cap in GiB. A breach kills the run.
    #[arg(long, default_value_t = 56.0)]
    rss_cap_gib: f64,
    /// Per-device VRAM cap in GiB. A breach kills the run. **Omit it and the
    /// cap follows the plan**: the plan fills the card, so a literal below it
    /// kills a legitimate chunk size, which is what 15.5 GiB did to every
    /// 448-token run. An explicit value is still enforced as given, and a run
    /// whose plan needs more than it is refused before the first sample.
    #[arg(long, value_name = "GIB")]
    vram_cap_gib: Option<f64>,
    /// Watchdog poll interval in milliseconds.
    #[arg(long, default_value_t = 1000)]
    poll_ms: u64,
    /// Directory for `gpu.lock` and `ledger.jsonl`.
    #[arg(long, default_value = ".agents/perf", value_name = "DIR")]
    perf_dir: PathBuf,
}

fn main() -> ExitCode {
    // A measurement from a binary older than the core it links is a wrong number
    // (I-086: three lanes were lost to exactly that). Refuse rather than report.
    if let Err(stale) = inferno_host::perf::freshness::check() {
        eprintln!("perfbench: {stale}");
        return ExitCode::from(EXIT_NOT_REPORTED);
    }
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("perfbench: {error}");
            ExitCode::from(EXIT_NOT_REPORTED)
        }
    }
}

fn run(cli: Cli) -> Result<u8, String> {
    let config = RunConfig {
        samples: cli.samples,
        warmup: cli.warmup,
        caps: MemoryCaps {
            rss_bytes: gib_to_bytes(cli.rss_cap_gib, "rss-cap-gib")?,
            vram_bytes: DEFAULT_VRAM_CAP_BYTES,
        },
        vram_cap: cli
            .vram_cap_gib
            .map(|gib| gib_to_bytes(gib, "vram-cap-gib"))
            .transpose()?,
        poll_interval: Duration::from_millis(cli.poll_ms.max(1)),
        // A cap breach is a kill, not a warning: the watchdog thread writes its
        // killed ledger line and exits before the in-flight sample can continue.
        exit_on_breach: true,
    };
    config.validate().map_err(|error| error.to_string())?;

    let mut cli = cli;
    let ids = if cli.ids.is_empty() {
        cli.study_source = "perfbench published default".to_owned();
        DEFAULT_IDS.to_vec()
    } else {
        cli.study_source = "perfbench --ids".to_owned();
        cli.ids.clone()
    };
    if cli.scenario != Scenario::Forward && ids.is_empty() {
        return Err("the scenario needs at least one token id".to_owned());
    }
    if cli.scenario == Scenario::Decode && cli.steps == 0 {
        return Err("--steps must be at least one for the decode scenario".to_owned());
    }
    if cli.scenario == Scenario::Stream && cli.prompt_tokens == 0 {
        return Err("--scenario stream needs --prompt-tokens".to_owned());
    }
    if cli.scenario == Scenario::DecodeAfterPrefill {
        if cli.prompt_tokens == 0 {
            return Err(
                "--scenario decode-after-prefill needs --prompt-tokens: the prefill's length"
                    .to_owned(),
            );
        }
        if cli.ids_b.is_empty() {
            return Err(
                "--scenario decode-after-prefill needs --ids-b: the other session's prompt"
                    .to_owned(),
            );
        }
    }

    // The panel follows the rank the scenario drives: rank r runs on CUDA
    // device r, and this box enumerates NVML in the same order (a homogeneous
    // four-card machine), so the panel and the scenario are on one device. The
    // summary records the device index and name it opened so a mismatch would
    // be visible rather than silent.
    let meter: Arc<dyn SampleMeter> = match NvmlSource::open(cli.rank) {
        Ok(source) => Arc::new(EfficiencySampler::start(
            Box::new(source),
            Duration::from_millis(cli.sample_ms).max(MIN_SAMPLE_INTERVAL),
        )),
        Err(reason) => Arc::new(EfficiencySampler::unavailable(cli.rank, reason)),
    };

    let environment = LocalEnvironment::discover()?;
    let harness = Harness::new(
        PerfPaths::new(cli.perf_dir.clone()),
        config.clone(),
        Box::new(environment.clone()),
        Arc::new(environment),
    )
    .with_meter(Arc::clone(&meter));
    let mut source = CheckpointScenario::new(&cli, ids);
    let report = harness
        .run(&mut source)
        .map_err(|error| error.to_string())?;

    match report.record.outcome {
        Outcome::Reported => {
            let (median, p10, p90) = report
                .timing()
                .ok_or_else(|| "the ledger says reported but carries no median".to_owned())?;
            println!(
                "{}: median {median:.3} ms, p10 {p10:.3} ms, p90 {p90:.3} ms over {} samples",
                report.record.scenario,
                report.record.samples_ms.len()
            );
        }
        outcome => {
            let reason = report
                .record
                .void_reason
                .as_deref()
                .unwrap_or("no reason recorded");
            let code = report.record.code.as_deref().unwrap_or("no-code");
            eprintln!(
                "{}: outcome={outcome:?} code={code}: {reason}",
                report.record.scenario
            );
        }
    }
    print_panel(report.record.efficiency.as_ref());
    println!("ledger: {}", report.ledger_path.display());
    if let Some(notes) = report.record.notes.as_deref() {
        println!("{}", report.record.scenario);
        println!("  {notes}");
    }
    Ok(report.exit_code())
}

/// Prints one spread as `median [p10, p90]` in `unit`, or `n/a`.
fn spread_text(field: Option<&Spread>, unit: &str) -> String {
    match field {
        Some(spread) => format!(
            "{:.3} [{:.3}, {:.3}] {unit}",
            spread.median, spread.p10, spread.p90
        ),
        None => "n/a".to_owned(),
    }
}

/// Prints the efficiency panel below the timing line: medians of ≥6 with
/// p10/p90, the sampler's measured cost and the energy audit.
fn print_panel(panel: Option<&EfficiencySummary>) {
    let Some(panel) = panel else {
        println!("efficiency: no panel (this run had no meter)");
        return;
    };
    if let Some(reason) = panel.unavailable.as_deref() {
        println!("efficiency: unavailable — {reason}");
        return;
    }
    println!(
        "efficiency (device {} {}, median [p10, p90] over {} windows):",
        panel.device_index, panel.device_name, panel.windows
    );
    // Said before the numbers, not after them: a block whose CPU and total
    // energy are absent is partial, and a reader who meets `n/a` in the energy
    // line first will read the rest as measured. No column here can fail the
    // run - a missing one is this line.
    let unavailable = panel.unavailable_columns();
    if !unavailable.is_empty() {
        println!(
            "  n/a       {} (auxiliary telemetry this box did not answer; the wall is measured)",
            unavailable.join(", ")
        );
    }
    println!(
        "  energy    gpu {}  cpu {}  total {}",
        spread_text(panel.gpu_energy_j.as_ref(), "J"),
        spread_text(panel.cpu_energy_j.as_ref(), "J"),
        spread_text(panel.total_energy_j.as_ref(), "J")
    );
    println!(
        "  power     avg {}  sampled {}  peak {}",
        spread_text(panel.avg_power_w.as_ref(), "W"),
        spread_text(panel.sampled_mean_power_w.as_ref(), "W"),
        spread_text(panel.peak_power_w.as_ref(), "W")
    );
    println!(
        "  sm util   mean {}  max {}",
        spread_text(panel.sm_util_mean_pct.as_ref(), "%"),
        spread_text(panel.sm_util_max_pct.as_ref(), "%")
    );
    println!(
        "  mem util  mean {}  max {}",
        spread_text(panel.mem_util_mean_pct.as_ref(), "%"),
        spread_text(panel.mem_util_max_pct.as_ref(), "%")
    );
    println!(
        "  clocks    sm {}  mem {}",
        spread_text(panel.sm_clock_mean_mhz.as_ref(), "MHz"),
        spread_text(panel.mem_clock_mean_mhz.as_ref(), "MHz")
    );
    let histogram: Vec<String> = panel
        .pstate_histogram
        .iter()
        .enumerate()
        .filter(|(_, count)| **count > 0)
        .map(|(state, count)| format!("P{state}={count}"))
        .collect();
    match panel.pstate_mode {
        Some(state) => println!("  pstate    P{state} ({})", histogram.join(" ")),
        None => println!("  pstate    n/a"),
    }
    println!(
        "  throttle  0x{:x} {}",
        panel.throttle_reasons,
        if panel.throttle_names.is_empty() {
            "none".to_owned()
        } else {
            panel.throttle_names.join(", ")
        }
    );
    println!(
        "  vram      start {}  end {}  peak {}",
        spread_text(panel.vram_start_bytes.as_ref(), "B"),
        spread_text(panel.vram_end_bytes.as_ref(), "B"),
        spread_text(panel.vram_peak_bytes.as_ref(), "B")
    );
    println!(
        "  per token gpu {}  cpu {}  total {}",
        spread_text(panel.gpu_j_per_token.as_ref(), "J/tok"),
        spread_text(panel.cpu_j_per_token.as_ref(), "J/tok"),
        spread_text(panel.total_j_per_token.as_ref(), "J/tok")
    );
    println!(
        "  traffic   bytes {}  achieved {}  = {} of 427 GB/s = {} of 6.73 GiB/s link",
        spread_text(panel.bytes_per_token.as_ref(), "B/tok"),
        spread_text(panel.achieved_bytes_per_second.as_ref(), "B/s"),
        spread_text(panel.pct_of_hbm_roofline.as_ref(), "%"),
        spread_text(panel.pct_of_pcie_link.as_ref(), "%")
    );
    println!(
        "  gpu busy  {}  (SM util x time)",
        spread_text(panel.gpu_busy_seconds.as_ref(), "s")
    );
    println!(
        "  sampler   {:.1} µs/read mean, {:.1} max, {} reads; window bracket {:.1} µs mean, {:.1} max",
        panel.periodic_read_us_mean,
        panel.periodic_read_us_max,
        panel.reads,
        panel.bracket_read_us_mean,
        panel.bracket_read_us_max
    );
    if let Some(audit) = panel.energy_audit.as_ref() {
        println!(
            "  energy audit  sampled {:.3} J of {:.3} J counter delta (gap {:.2} %, tolerance {:.1} %, {}); \
             J/token x tokens vs counter: residual {:.6} J vs resolution {:.6} J ({})",
            audit.sampled_j,
            audit.run_counter_j,
            audit.gap_fraction * 100.0,
            audit.gap_tolerance * 100.0,
            if audit.run_covered { "covered" } else { "GAP" },
            audit.token_sum_residual_j,
            audit.resolution_j,
            if audit.arithmetic_consistent {
                "consistent"
            } else {
                "INCONSISTENT"
            }
        );
        if !audit.run_covered {
            println!(
                "               the gap is work outside the timed windows (a reset, the \
                 decode scenario's untimed prefill, or the panel's own bracket \
                 reads), not panel error"
            );
        }
    }
    if !panel.unavailable_fields.is_empty() {
        println!("  unavailable: {}", panel.unavailable_fields.join("; "));
    }
}

/// The real checkpoint, opened once and sampled through the public ABI.
struct CheckpointScenario {
    /// `--scenario curve`: the prompt length walked chunk by chunk, zero for
    /// every other scenario.
    prompt_tokens: u32,
    /// Dropped first: the models borrow the sessions below them. One entry for
    /// `replica`, four for `tp4` (indexed by rank).
    models: Vec<LoadedModel>,
    devices: Vec<DeviceSession>,
    plan: Option<Session>,
    /// The deployment this run measures: it decides how many models are open
    /// and whether a sample is one forward or four.
    dense_mode: DenseModeArg,
    scenario: Scenario,
    ids: Vec<u32>,
    /// The other session's prompt for `--scenario decode-after-prefill`, cycled
    /// to `--prompt-tokens` and prefilled between the two decode bursts. Empty
    /// for every other scenario.
    ids_b: Vec<u32>,
    layer: u32,
    steps: u32,
    rank: u32,
    context: u32,
    /// Tokens prefilled untimed before each timed `forward` (`--past-tokens`).
    past_tokens: u32,
    /// The fetch attribution each sample's own report carried, in sample order.
    counters: Vec<Counters>,
    /// The transport control's per-sample reports (`--scenario copy`).
    baselines: Vec<inferno_host::load::CopyBaseline>,
    /// One expert slab's bytes, from the core's own rank plan. The cold-fetch
    /// counters are counts of slabs, so this is what turns them into bytes.
    /// `None` when the plan did not answer; the panel then reports bytes/token
    /// as unavailable rather than as zero.
    slab_bytes: Option<u64>,
    /// Where this run's ids came from, for the ledger's study field.
    study_source: String,
}

/// The fetch attribution one sample reported: what the tier moved, how long
/// the host spent assembling it, and how much of the transport ran under
/// compute. A timing alone cannot say which of those moved the median.
#[derive(Debug, Clone, Copy, Default)]
struct Counters {
    tokens: u32,
    cold_fetches: u32,
    fetch_bytes: u64,
    fetch_ns: u64,
    assemble_ns: u64,
    span_ns: u64,
    exposed_ns: u64,
    overlapped_ns: u64,
    moe_ns: u64,
    elapsed_ns: u64,
    /// Host wall time the layer split's residual handoff cost this rank, and the
    /// part of it that was waiting for a ring slot or a peer's publish. Zero on
    /// every deployment that is not a layer split; with one, their ratio is what
    /// says whether the pipeline's depth is being used.
    handoff_ns: u64,
    hop_wait_ns: u64,
}

impl Counters {
    fn from_forward(report: &inferno_host::load::ForwardReport) -> Counters {
        Counters {
            tokens: report.tokens,
            cold_fetches: report.cold_fetches,
            fetch_bytes: report.cold_fetch_bytes,
            fetch_ns: report.cold_fetch_ns,
            assemble_ns: report.assemble_ns,
            span_ns: report.fetch_span_ns,
            exposed_ns: report.fetch_exposed_ns,
            overlapped_ns: report.fetch_overlapped_ns,
            moe_ns: report.moe_ns,
            elapsed_ns: report.elapsed_ns,
            handoff_ns: report.handoff_ns,
            hop_wait_ns: report.hop_wait_ns,
        }
    }

    /// Adds one chunk's forward counters into a prompt's sums (`sample_stream`):
    /// the streaming scenario reports one row per chunk and the ledger's notes
    /// want the prompt's per-token terms, so the slowest rank's chunks are summed
    /// here and `notes` divides the sums by their own token count.
    fn add_forward(&mut self, report: &inferno_host::load::ForwardReport) {
        let chunk = Counters::from_forward(report);
        self.tokens = self.tokens.saturating_add(chunk.tokens);
        self.cold_fetches = self.cold_fetches.saturating_add(chunk.cold_fetches);
        self.fetch_bytes = self.fetch_bytes.saturating_add(chunk.fetch_bytes);
        self.fetch_ns = self.fetch_ns.saturating_add(chunk.fetch_ns);
        self.assemble_ns = self.assemble_ns.saturating_add(chunk.assemble_ns);
        self.span_ns = self.span_ns.saturating_add(chunk.span_ns);
        self.exposed_ns = self.exposed_ns.saturating_add(chunk.exposed_ns);
        self.overlapped_ns = self.overlapped_ns.saturating_add(chunk.overlapped_ns);
        self.moe_ns = self.moe_ns.saturating_add(chunk.moe_ns);
        self.elapsed_ns = self.elapsed_ns.saturating_add(chunk.elapsed_ns);
        self.handoff_ns = self.handoff_ns.saturating_add(chunk.handoff_ns);
        self.hop_wait_ns = self.hop_wait_ns.saturating_add(chunk.hop_wait_ns);
    }

    fn from_step(report: &inferno_host::engine::loaded::StepReport) -> Counters {
        Counters {
            tokens: 1,
            cold_fetches: report.cold_fetches,
            fetch_bytes: report.cold_fetch_bytes,
            fetch_ns: report.cold_fetch_ns,
            assemble_ns: report.assemble_ns,
            span_ns: report.fetch_span_ns,
            exposed_ns: report.fetch_exposed_ns,
            overlapped_ns: report.fetch_overlapped_ns,
            moe_ns: report.moe_ns,
            elapsed_ns: report.elapsed_ns,
            handoff_ns: report.handoff_ns,
            hop_wait_ns: report.hop_wait_ns,
        }
    }

    /// Adds one decode step's counters into a burst's sums. The notes divide
    /// every field by the counter's own token count, so a summed burst gives
    /// the same per-token terms a single-step sample reported.
    fn add_step(&mut self, report: &inferno_host::engine::loaded::StepReport) {
        let step = Counters::from_step(report);
        self.tokens = self.tokens.saturating_add(step.tokens);
        self.cold_fetches = self.cold_fetches.saturating_add(step.cold_fetches);
        self.fetch_bytes = self.fetch_bytes.saturating_add(step.fetch_bytes);
        self.fetch_ns = self.fetch_ns.saturating_add(step.fetch_ns);
        self.assemble_ns = self.assemble_ns.saturating_add(step.assemble_ns);
        self.span_ns = self.span_ns.saturating_add(step.span_ns);
        self.exposed_ns = self.exposed_ns.saturating_add(step.exposed_ns);
        self.overlapped_ns = self.overlapped_ns.saturating_add(step.overlapped_ns);
        self.moe_ns = self.moe_ns.saturating_add(step.moe_ns);
        self.elapsed_ns = self.elapsed_ns.saturating_add(step.elapsed_ns);
        self.handoff_ns = self.handoff_ns.saturating_add(step.handoff_ns);
        self.hop_wait_ns = self.hop_wait_ns.saturating_add(step.hop_wait_ns);
    }
}

/// One rank's streamed prompt: the rank, every chunk's report in order, and the
/// completion instant of each chunk in nanoseconds since the stream's start gate.
/// Named because the spawn closure returns it and a tuple type spelled inline is
/// three `Vec`s deep.
type RankStream = (u32, Vec<ForwardReport>, Vec<u64>);

/// One rank's model lent to one thread. `LoadedModel` owns a raw handle and is
/// not `Send` by itself; each thread gets a **unique** borrow of one rank's
/// model, and the core re-establishes that rank's CUDA context on every call.
struct ThreadModel<'a> {
    model: &'a mut LoadedModel,
    rank: usize,
}

// SAFETY: one model per thread, one unique borrow each, and the core
// re-establishes the model's context on every entry.
unsafe impl Send for ThreadModel<'_> {}

impl ThreadModel<'_> {
    fn forward(self, ids: &[u32]) -> ForwardReport {
        let rank = self.rank;
        self.model
            .forward_ids(ids)
            .unwrap_or_else(|error| panic!("rank {rank}: forward refused: {error}"))
    }

    /// One rank's `forward_ids` with its refusal returned rather than panicked:
    /// the streaming scenario keeps the lent model alive across every chunk, so
    /// it cannot consume it to report a failure. A method on the wrapper rather
    /// than a field access on purpose - a closure that touches `lent.model`
    /// captures the `&mut LoadedModel` alone, which is not `Send`, and the
    /// thread spawn refuses to compile.
    fn try_forward(&mut self, ids: &[u32]) -> Result<ForwardReport, String> {
        let rank = self.rank;
        self.model
            .forward_ids(ids)
            .map_err(|error| format!("rank {rank}: forward refused: {error}"))
    }

    /// One rank's share of a **four-rank decode burst**: open the rank's
    /// sequence, wait for the start gate, then walk `--steps` single-token
    /// steps, the tail rank relaying each id its next step appends.
    ///
    /// Every rank's prompt prefill is setup and stays before the gate; the
    /// burst's steps are what the gate's release times. A rank that leaves
    /// early returns `Err`, which drops its receiver and so stops the tail at
    /// its next relay rather than leaving it stepping a dead pipeline.
    ///
    /// **Why the token chain is a relay.** A four-rank step is one walk of the
    /// model spread across the ranks: rank `r` owns its layer range and hands
    /// the residual to `r + 1`, and the argmax the next step appends is the last
    /// stage's (`loaded.zig`'s `rankOwnsTail`). Every rank therefore walks the
    /// same id, and no rank can start step `p` before the tail has produced it —
    /// the chain is serial by data dependency, which is why a layer-split decode
    /// is one model pass per token.
    fn decode_burst(self, wiring: DecodeWiring<'_>) -> Result<(u32, Counters), String> {
        let rank = self.rank;
        let mut sequence = match self.model.sequence(wiring.ids) {
            Ok(sequence) => {
                let _ = wiring.opened.send(Ok(()));
                sequence
            }
            Err(error) => {
                let message = format!("rank {rank}: the decode prefill failed: {error}");
                let _ = wiring.opened.send(Err(message.clone()));
                return Err(message);
            }
        };
        if !wiring.gate.recv_timeout(DECODE_START_WAIT).unwrap_or(false) {
            return Err(format!("rank {rank}: the burst was not launched"));
        }
        let mut counters = Counters::default();
        let mut pending = sequence.open_report().next_token;
        let tail = rank == wiring.tail;
        // `INFERNO_DECODE_IDS` prints the id sequence the tail rank appends, so a
        // change that claims to be bit-identical can be checked on the whole
        // 64-step argmax sequence rather than on a wall time. Off by default and
        // read once here: the wall arm must not print on its critical path.
        let dump_ids = std::env::var_os("INFERNO_DECODE_IDS").is_some() && tail;
        let mut appended: Vec<u32> = Vec::new();
        if tail {
            if dump_ids {
                appended.push(pending);
            }
            for outbox in &wiring.outboxes {
                let _ = outbox.send(pending);
            }
        }
        for step in 0..wiring.steps {
            let token = if tail {
                pending
            } else {
                wiring
                    .inbox
                    .recv_timeout(DECODE_TOKEN_WAIT)
                    .map_err(|_| format!("rank {rank}: no id for step {step}"))?
            };
            let report = sequence
                .step(token)
                .map_err(|error| format!("rank {rank}: decode step {step} failed: {error}"))?;
            if report.all_finite != 1 {
                return Err(format!(
                    "rank {rank}: decode step {step} was not finite (position {})",
                    report.position
                ));
            }
            counters.add_step(&report);
            if tail {
                pending = report.next_token;
                if dump_ids {
                    appended.push(pending);
                }
                // **Only a step with a consumer gets a broadcast.** The id a
                // final step produces is appended by nobody: every rank walks
                // exactly `steps` ids, and the last one each rank needs is the
                // one the tail broadcast after step `steps - 2`. Sending the
                // final id as well made the burst race its own teardown - the
                // peers have dropped their receivers by then, and the tail
                // failed the run with "a peer rank hung up" - which only stayed
                // hidden while every rank's close spent its 85 ms zeroing the
                // forward region through the host staging window.
                if step + 1 < wiring.steps {
                    for outbox in &wiring.outboxes {
                        outbox
                            .send(pending)
                            .map_err(|_| format!("rank {rank}: a peer rank hung up"))?;
                    }
                }
            }
        }
        if dump_ids {
            let text: Vec<String> = appended.iter().map(|id| id.to_string()).collect();
            eprintln!("decode ids ({}): {}", appended.len(), text.join(","));
        }
        Ok((rank as u32, counters))
    }
}

/// One rank's share of a four-rank decode burst's wiring: what it is told
/// before the gate, the gate itself, the ids its next step appends and (for the
/// tail rank only) the channels it relays them on.
///
/// A value per thread rather than shared references because a `Receiver` is
/// `Send` but not `Sync`: the receiver each rank reads is its own.
struct DecodeWiring<'a> {
    ids: &'a [u32],
    tail: usize,
    steps: u32,
    opened: Sender<Result<(), String>>,
    gate: Receiver<bool>,
    inbox: Receiver<u32>,
    outboxes: Vec<Sender<u32>>,
}

impl CheckpointScenario {
    fn new(cli: &Cli, ids: Vec<u32>) -> CheckpointScenario {
        CheckpointScenario {
            models: Vec::new(),
            devices: Vec::new(),
            plan: None,
            dense_mode: cli.dense_mode,
            scenario: cli.scenario,
            ids,
            layer: cli.layer,
            steps: cli.steps,
            rank: cli.rank,
            context: cli.context,
            past_tokens: cli.past_tokens,
            prompt_tokens: cli.prompt_tokens,
            ids_b: cli.ids_b.clone(),
            counters: Vec::new(),
            baselines: Vec::new(),
            slab_bytes: None,
            study_source: cli.study_source.clone(),
        }
    }

    /// The declared time budget for this run, derived from the 2026-12-03
    /// measurements rather than guessed: a prefill is ~25 ms/token at short
    /// context and ~216 ms/token at `past` 4,000, and a decode step is
    /// ~100-220 ms depending on context. A 4x overshoot is a kill, and
    /// exceeding the expectation is a finding to diagnose (time-blindness).
    fn declared_budget(&self) -> ledger::Budget {
        let per_unit_ms = match self.scenario {
            Scenario::Forward => 25.0_f64.max(1.2 * f64::from(self.past_tokens).max(1.0) / 20.0),
            Scenario::Decode => 250.0,
            // Two bursts and a prefill of `prompt_tokens` per sample, whose
            // dominant term is the prefill at the forward scenario's rate.
            Scenario::DecodeAfterPrefill => {
                250.0 + 25.0 * f64::from(self.prompt_tokens.max(1)) / f64::from(self.steps.max(1))
            }
            // A streamed prompt is `prompt_tokens` prefilled tokens, the same
            // unit the forward scenario prices at 25 ms/token.
            Scenario::Stream => 25.0,
            _ => 250.0,
        };
        let units = match self.scenario {
            Scenario::Forward => f64::from(self.ids.len() as u32),
            Scenario::Decode => f64::from(self.steps.max(1)),
            // The unit is one burst step: a sample covers two bursts and one
            // prefill, and the budget above charges the prefill to them.
            Scenario::DecodeAfterPrefill => 2.0 * f64::from(self.steps.max(1)),
            Scenario::Stream => f64::from(self.prompt_tokens.max(1)),
            _ => f64::from(self.steps.max(1)),
        };
        let expected = 2_000.0_f64.max(per_unit_ms * units);
        ledger::Budget::judge(
            Some(expected),
            Some(expected * 4.0),
            "derived: 2026-12-03 measurements, 25 ms/token short-context prefill and 250 ms decode step",
            0.0,
        )
    }

    /// Prefills `--past-tokens` ids, untimed, so the timed `forward` runs at that
    /// `past`. The ids are the measured list cycled to the length asked for, and
    /// the prefix is fed in the plan's own chunk so it is the same sequence the
    /// engine would prefill; the state carries between the calls, which is the
    /// documented continuation (`prefill_logits_at`).
    /// The prefix's own ids: the measured list cycled to `past_tokens`. Both
    /// the one-rank and the four-rank path feed exactly this sequence, so the
    /// two shapes reach the same `past` on the same ids.
    fn cycled_prefix(past_tokens: u32, ids: &[u32]) -> Result<Vec<u32>, String> {
        let wanted = usize::try_from(past_tokens)
            .map_err(|_| format!("--past-tokens {past_tokens} does not fit a usize"))?;
        if ids.is_empty() {
            return Err("the prefix needs at least one id".to_owned());
        }
        let mut prefix: Vec<u32> = Vec::with_capacity(wanted);
        while prefix.len() < wanted {
            let take = wanted - prefix.len();
            prefix.extend(ids.iter().copied().take(take.min(ids.len())));
        }
        if prefix.len() != wanted {
            return Err(format!(
                "the prefix built {} ids for the {wanted} asked for",
                prefix.len()
            ));
        }
        Ok(prefix)
    }

    /// The width one untimed prefix forward carries: half the plan's bound, so
    /// no prefix forward carries the measured chunk's token count
    /// (`INFERNO_KERNEL_AUDIT_TOKENS` picks its forward by token count, and a
    /// prefix the same size would be the one the launch table described).
    ///
    /// The caller passes `chunk_tokens_max`, **not** `chunk_tokens`.
    /// `PrefillLimits::chunk_tokens` is capped by the head's logits window - 66
    /// rows - so a prefix built from it is walked in **33-token forwards**: at
    /// `--past-tokens 49152` that is 1,489 forwards per prefix, measured at 91 ms
    /// of host-blocked copy-site barriers each, i.e. 17 minutes per sample
    /// against the 28.8 s the measured chunk itself took. It is the plan's chunk
    /// the prefix is prefilled in, as the flag's doc comment says.
    fn prefix_chunk(chunk_tokens: u32) -> Result<usize, String> {
        let chunk = usize::try_from(chunk_tokens)
            .map_err(|_| "the plan's chunk does not fit a usize".to_owned())?
            .max(2)
            / 2;
        if chunk == 0 {
            return Err("the prefix needs a chunk".to_owned());
        }
        Ok(chunk)
    }

    /// One **four-rank** forward of `ids` with no timing: every rank's model
    /// runs on its own thread, because the dense gather's and the head gather's
    /// rendezvous wait for all four. The reports are every rank's own, and the
    /// caller owns the meter: this is the unit both a timed sample and an
    /// untimed prefix forward are made of.
    fn forward_four_ranks(
        models: &mut [LoadedModel],
        ids: &[u32],
    ) -> Result<Vec<(u32, ForwardReport)>, String> {
        let reports: Vec<(u32, ForwardReport)> = std::thread::scope(|scope| {
            let handles: Vec<_> = models
                .iter_mut()
                .enumerate()
                .map(|(rank, model)| {
                    let lent = ThreadModel { model, rank };
                    scope.spawn(move || (rank as u32, lent.forward(ids)))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a rank thread panicked"))
                .collect()
        });
        for (rank, report) in &reports {
            if report.all_finite != 1 {
                return Err(format!(
                    "rank {rank}'s forward was not finite (layer mask {:#x})",
                    report.layer_finite
                ));
            }
            if report.tokens != ids.len() as u32 {
                return Err(format!(
                    "rank {rank} reported {} tokens for {} ids",
                    report.tokens,
                    ids.len()
                ));
            }
        }
        Ok(reports)
    }

    /// Whether the per-rank fetch attribution was asked for. The core's own
    /// switch is `INFERNO_FETCH_AUDIT` (its presence, not its value), and the
    /// curve reads the same one so a curve run without it prints exactly what
    /// the recorded curves printed.
    fn fetch_audit_asked() -> bool {
        std::env::var_os("INFERNO_FETCH_AUDIT").is_some()
    }

    /// One line per rank: the forward's wall, its own MoE time, the residual
    /// hop's move and wait, its compute, and the tier's fetch terms.
    ///
    /// **Every rank's own numbers**, because a pipeline's wall is the slowest
    /// stage's and the question a depth asks is *which* stage that is and how
    /// much of it is waiting. A four-rank split that does not speed up needs
    /// this line: `compute` is the forward minus the residual hop, `hop` is
    /// the rendezvous plus the copy, and `wait` is the part of the hop that
    /// was blocked on a ring slot or on a peer's publish.
    fn print_rank_reports(reports: &[(u32, ForwardReport)]) {
        for (rank, report) in reports {
            // The hop's two terms are disjoint by construction
            // (`model/exec.zig`'s `Timings`): `handoff_ns` moves the bytes,
            // `hop_wait_ns` waits for a ring slot or a peer's publish.
            let wait = report.hop_wait_ns.min(report.elapsed_ns);
            let hop = report
                .handoff_ns
                .saturating_add(wait)
                .min(report.elapsed_ns);
            // The tier's own terms, per rank: the bytes this rank moved, the
            // rate that is those bytes over the device-measured fetch span, and
            // the part of the span the compute stream waited for. The rate is
            // the same ratio the ledger's `notes` line reports for the slowest
            // rank, so a rank's line and the summary are one arithmetic - and
            // `fan_out` (the wall) minus each rank's `exposed` is what a supply
            // mechanism would have to remove to matter. `assemble` is the host
            // thread's share of the same span: a slab the pool keeps elsewhere
            // is rebuilt from the checkpoint mapping here, and it is the reason
            // a streamed walk was assembly-bound rather than link-bound.
            let fetch_bytes = report.cold_fetch_bytes as f64;
            let fetch_rate = if report.fetch_span_ns == 0 {
                0.0
            } else {
                fetch_bytes / report.fetch_span_ns as f64
            };
            eprintln!(
                "perfbench: rank {rank}: forward {:.1} ms, moe {:.1} ms, hop {:.1} ms \
                 (move {:.1} ms, wait {:.1} ms), compute {:.1} ms, cold fetches {}, \
                 fetch {:.3} GB at {:.2} GB/s over {:.1} ms span, assemble {:.1} ms, \
                 exposed {:.1} ms, overlapped {:.1} ms",
                report.elapsed_ns as f64 / 1e6,
                report.moe_ns as f64 / 1e6,
                hop as f64 / 1e6,
                hop.saturating_sub(wait) as f64 / 1e6,
                wait as f64 / 1e6,
                report.elapsed_ns.saturating_sub(hop) as f64 / 1e6,
                report.cold_fetches,
                fetch_bytes / 1e9,
                fetch_rate,
                report.fetch_span_ns as f64 / 1e6,
                report.assemble_ns as f64 / 1e6,
                report.fetch_exposed_ns as f64 / 1e6,
                report.fetch_overlapped_ns as f64 / 1e6,
            );
        }
    }

    /// The long-prompt curve: the ids cycled to `--prompt-tokens`, walked one
    /// chunk at a time **from an empty context**, each chunk timed and printed.
    ///
    /// **Why a scenario and not a loop of `--past-tokens` runs.** The same
    /// prompt walked as one chunk at `past` = 49,152 costs 19,679 ms and is 47 %
    /// pipeline fill: (stages-1)/n_slices of the slowest stage, by construction.
    /// A prompt of fourteen chunks pays that fill three times over fourteen
    /// slices instead of three times over four - so the isolated chunk is not
    /// the long-prompt number, and the peer engine's 3,882 t/s average is a
    /// long-prompt number. This is the missing measurement, and the per-chunk
    /// line is what says whether the curve accelerates (theirs does: 2,298 cold
    /// chunk -> 3,882 average -> 5,500 tail) or decelerates.
    ///
    /// The chunk width is the plan's own `chunk_tokens_max`, so the curve is
    /// the same shape the wall arms measure; the arena's hit rate and the tier's
    /// fetch counters are printed by the core, per forward, so one chunk's line
    /// here and its own rank lines in the log are the same forward.
    fn sample_curve(&mut self, meter: &dyn SampleMeter) -> Result<Duration, String> {
        assert!(self.prompt_tokens > 0, "the curve needs --prompt-tokens");

        let prompt = Self::cycled_prefix(self.prompt_tokens, &self.ids)?;
        for model in self.models.iter_mut() {
            model
                .reset()
                .map_err(|error| format!("the reset failed: {error}"))?;
        }
        let chunk = Self::prefix_chunk(
            self.models[0]
                .prefill_limits()
                .map_err(|error| format!("the prefill limits are unavailable: {error}"))?
                .chunk_tokens_max,
        )?;
        let start = meter.begin();
        let started = Instant::now();
        let mut context: usize = 0;
        let mut index: usize = 0;
        for part in prompt.chunks(chunk) {
            let at = Instant::now();
            let reports: Vec<(u32, ForwardReport)> = if self.models.len() > 1 {
                let reports = Self::forward_four_ranks(&mut self.models, part)?;
                // The split's own completion check: a forward that was not
                // finite is a wrong curve, not a slow one.
                assert_eq!(reports.len(), self.models.len());
                reports
            } else {
                let report = self
                    .models
                    .first_mut()
                    .ok_or_else(|| "prepare was not called".to_owned())?
                    .forward_ids(part)
                    .map_err(|error| format!("chunk {} failed: {error}", index + 1))?;
                assert_eq!(report.tokens as usize, part.len());
                vec![(0, report)]
            };
            let ms = at.elapsed().as_secs_f64() * 1e3;
            context += part.len();
            index += 1;
            println!(
                "curve chunk={index} context={context} tokens={} ms={ms:.3} t_s={:.0}",
                part.len(),
                part.len() as f64 * 1e3 / ms
            );
            // The chunk's own wall decomposes into `exposed` (the tier's
            // fetch blocking this rank), `hop` (the residual handoff and the
            // wait for a peer) and the rest (compute). Fresh tokens and a warm
            // repeat differ in the tier's terms, and this is the only place
            // the curve's per-chunk reports are in hand to say which one moved.
            if Self::fetch_audit_asked() {
                eprintln!("perfbench: curve chunk={index} context={context} ranks:");
                Self::print_rank_reports(&reports);
            }
        }
        let elapsed = started.elapsed();
        let seconds = elapsed.as_secs_f64();
        println!(
            "curve average: chunks={index} tokens={context} ms={:.3} t_s={:.0}",
            seconds * 1e3,
            context as f64 / seconds
        );
        meter.end(
            start,
            elapsed,
            SampleFacts {
                tokens: u64::try_from(context).unwrap_or(u64::MAX),
                engine_bytes: None,
            },
        );
        Ok(elapsed)
    }

    /// **The streaming prefill**: the ids cycled to `--prompt-tokens`, walked
    /// one plan chunk (`chunk_tokens_max`) at a time **back to back**, with one
    /// thread per rank kept alive for the whole prompt.
    ///
    /// **What it is measured against.** `sample_curve` and `sample_four_ranks`
    /// call `forward_four_ranks` once per chunk, and that function spawns four
    /// rank threads, joins all four, and only then returns - so rank 0 cannot
    /// start chunk `k + 1`'s first slice until rank 3 has finished chunk `k`'s
    /// head and its argmax has been downloaded. Every chunk therefore refills a
    /// four-stage conveyor from empty, and the wall at chunk 16,384 is
    /// `Sigma/8 + 7/8 * max + ~29 ms` with the `7/8 * max` term exactly that
    /// fill. No single-chunk scenario can see this: the barrier between chunks
    /// is the whole difference between the 3,690 ms one chunk costs and the
    /// ~2,760 ms the slowest rank's own slices cost.
    ///
    /// **What this scenario does instead.** Each rank's thread is spawned once,
    /// released with the others on a barrier, and walks every chunk's
    /// `forward_ids` call in order. The ranks never meet at a chunk boundary:
    /// the only cross-rank edges are the hop ring's own gates, and the ring's
    /// slot (`slice % depth`), its `slice`/`issued` counters, the gates'
    /// publish/copied counts and this rank's `State.length` are all monotone for
    /// the life of the process, so slices continue across chunk bounds exactly
    /// as they do within a chunk. Each rank processes slices in absolute order,
    /// so its KV cache, GDN recurrence, mRoPE rows and PLE n-gram history keep
    /// their causal order; nothing in the ring is reset at a chunk boundary.
    ///
    /// **What it prints.** One `stream chunk=` line per chunk, whose `ms` is the
    /// wall between consecutive `max over ranks` completion times (chunk 1's is
    /// from the start gate to the slowest rank's chunk-1 completion, so it
    /// carries the first chunk's fill). `stream steady:` is the mean of the
    /// post-first chunks - the wall a long prompt pays per chunk once the
    /// conveyor is full - and the harness's own t/s is the whole prompt's
    /// average, which still includes the one-time fill. With
    /// `INFERNO_FETCH_AUDIT` set, every chunk's per-rank reports are printed, so
    /// a chunk's rank lines and the chunk's own line are the same forward.
    ///
    /// **What it does not do.** It is the existing `forward_ids` call on
    /// persistent threads, not a new batched core ABI: the tail rank still
    /// downloads its argmax once per chunk (`runForwardIds`), which is a per-rank
    /// sync on rank 3 only and sits under its slack at this split, and the last
    /// slice of a chunk still sets the hop prefetch bound `next_tokens` to zero
    /// (the one thing in `exec.forward` that knows a chunk boundary), which
    /// exposes one copy on a receiving rank per boundary. Neither changes the
    /// steady wall while rank 0 is the bottleneck; a deferred readback and a
    /// cross-chunk `next_tokens` are what a production streaming ABI owes.
    fn sample_stream(&mut self, meter: &dyn SampleMeter) -> Result<Duration, String> {
        assert!(self.prompt_tokens > 0, "the stream needs --prompt-tokens");
        if self.models.is_empty() {
            return Err("prepare was not called".to_owned());
        }
        let prompt = Self::cycled_prefix(self.prompt_tokens, &self.ids)?;
        for model in self.models.iter_mut() {
            model
                .reset()
                .map_err(|error| format!("the reset failed: {error}"))?;
        }
        let chunk = usize::try_from(
            self.models[0]
                .prefill_limits()
                .map_err(|error| format!("the prefill limits are unavailable: {error}"))?
                .chunk_tokens_max,
        )
        .map_err(|_| "the plan's chunk does not fit a usize".to_owned())?;
        if chunk == 0 {
            return Err("the plan's chunk is zero".to_owned());
        }
        let parts: Vec<&[u32]> = prompt.chunks(chunk).collect();
        assert!(!parts.is_empty(), "the stream needs at least one chunk");
        let chunks = parts.len();
        let parties = self.models.len();
        // The ranks are released together, and the timer starts immediately
        // before the release, so chunk 1's wall carries the spawn the same way
        // `forward_four_ranks`'s wall does.
        let gate = Arc::new(std::sync::Barrier::new(parties));
        let start = meter.begin();
        let started = Instant::now();
        let joined: Result<Vec<RankStream>, String> = std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .models
                .iter_mut()
                .enumerate()
                .map(|(rank, model)| {
                    let mut lent = ThreadModel { model, rank };
                    let gate = Arc::clone(&gate);
                    let parts = &parts;
                    scope.spawn(move || -> Result<RankStream, String> {
                        gate.wait();
                        let mut reports = Vec::with_capacity(parts.len());
                        let mut done = Vec::with_capacity(parts.len());
                        for (index, part) in parts.iter().enumerate() {
                            let report = lent
                                .try_forward(part)
                                .map_err(|error| format!("{error} (chunk {})", index + 1))?;
                            done.push(started.elapsed().as_nanos() as u64);
                            reports.push(report);
                        }
                        Ok((rank as u32, reports, done))
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(parties);
            for handle in handles {
                match handle.join() {
                    Ok(result) => out.push(result?),
                    Err(_) => return Err("a rank thread panicked".to_owned()),
                }
            }
            Ok(out)
        });
        let elapsed = started.elapsed();
        let ranks = joined?;
        // Every rank's every chunk is checked before anything is printed, so a
        // non-finite chunk is a failed run and not a table with a row missing.
        for (rank, reports, done) in &ranks {
            assert_eq!(reports.len(), chunks, "rank {rank}: report count");
            assert_eq!(done.len(), chunks, "rank {rank}: completion count");
            for (index, (report, part)) in reports.iter().zip(parts.iter()).enumerate() {
                if report.all_finite != 1 {
                    return Err(format!(
                        "rank {rank}: chunk {} was not finite (layer mask {:#x})",
                        index + 1,
                        report.layer_finite
                    ));
                }
                if report.tokens != part.len() as u32 {
                    return Err(format!(
                        "rank {rank}: chunk {} reported {} tokens for {} ids",
                        index + 1,
                        report.tokens,
                        part.len()
                    ));
                }
            }
        }
        // The per-chunk wall: consecutive peaks of the ranks' completion times.
        // A chunk is finished when its last stage is, and subtracting the peaks
        // cancels the constant skew the stages hold in steady state.
        let peaks: Vec<u64> = (0..chunks)
            .map(|index| {
                ranks
                    .iter()
                    .map(|(_, _, done)| done[index])
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let millis = |nanos: u64| nanos as f64 / 1e6;
        let mut context: usize = 0;
        let mut steady_ns: u64 = 0;
        for (index, peak) in peaks.iter().enumerate() {
            let previous = if index == 0 { 0 } else { peaks[index - 1] };
            let wall = peak.saturating_sub(previous);
            context += parts[index].len();
            println!(
                "stream chunk={} context={context} tokens={} ms={:.3} t_s={:.0}",
                index + 1,
                parts[index].len(),
                millis(wall),
                parts[index].len() as f64 * 1e3 / millis(wall),
            );
            if index > 0 {
                steady_ns = steady_ns.saturating_add(wall);
            }
            if Self::fetch_audit_asked() {
                eprintln!(
                    "perfbench: stream chunk={} context={context} ranks:",
                    index + 1
                );
                let reports: Vec<(u32, ForwardReport)> = ranks
                    .iter()
                    .map(|(rank, reports, _)| (*rank, reports[index]))
                    .collect();
                Self::print_rank_reports(&reports);
            }
        }
        if chunks > 1 {
            let steady = millis(steady_ns / (chunks - 1) as u64);
            println!(
                "stream steady: chunks={} ms_per_chunk={steady:.3} t_s={:.0}",
                chunks - 1,
                chunk as f64 * 1e3 / steady,
            );
        }
        // The ledger's counters are the slowest rank's, summed over the prompt:
        // the same rank the single-chunk scenarios report, taken as the one with
        // the largest summed forward elapsed - the stage the pipeline is paced
        // by. `notes` divides every field by the sum's token count.
        let slowest = ranks
            .iter()
            .map(|(rank, reports, _)| {
                let summed: u64 = reports.iter().map(|report| report.elapsed_ns).sum();
                (*rank, summed, reports)
            })
            .max_by_key(|(_, summed, _)| *summed)
            .ok_or_else(|| "no rank ran".to_owned())?;
        let mut counters = Counters::default();
        for report in slowest.2 {
            counters.add_forward(report);
        }
        assert_eq!(
            counters.tokens as usize, context,
            "the stream's own token count"
        );
        let engine_bytes = self
            .slab_bytes
            .map(|bytes| u64::from(counters.cold_fetches).saturating_mul(bytes));
        self.counters.push(counters);
        meter.end(
            start,
            elapsed,
            SampleFacts {
                tokens: u64::try_from(context).unwrap_or(u64::MAX),
                engine_bytes,
            },
        );
        Ok(elapsed)
    }

    /// Prefills `--past-tokens` on a four-rank deployment. The ranks are ONE
    /// pipeline, so the prefix goes to all four **together**, one chunk per
    /// forward, exactly what the one-rank path asks of its one model.
    ///
    /// Measured defect this repairs: the flag was read only by the one-rank
    /// sample, so `--dense-mode layer-split --past-tokens N` silently measured a
    /// forward at `past` 0 - a long-context arm that was not at long context,
    /// which is the failure mode `tools/measure.sh`'s header records.
    fn prefill_prefix_four_ranks(&mut self) -> Result<(), String> {
        assert!(self.models.len() > 1);
        assert!(self.past_tokens > 0);

        let chunk = Self::prefix_chunk(
            self.models[0]
                .prefill_limits()
                .map_err(|error| format!("the prefill limits are unavailable: {error}"))?
                .chunk_tokens_max,
        )?;
        let prefix = Self::cycled_prefix(self.past_tokens, &self.ids)?;
        for part in prefix.chunks(chunk) {
            Self::forward_four_ranks(&mut self.models, part)?;
        }
        Ok(())
    }

    fn prefill_prefix(
        past_tokens: u32,
        ids: &[u32],
        model: &mut LoadedModel,
    ) -> Result<(), String> {
        let chunk = Self::prefix_chunk(
            model
                .prefill_limits()
                .map_err(|error| format!("the prefill limits are unavailable: {error}"))?
                .chunk_tokens_max,
        )?;
        let prefix = Self::cycled_prefix(past_tokens, ids)?;
        for part in prefix.chunks(chunk) {
            let report = model
                .forward_ids(part)
                .map_err(|error| format!("the untimed prefix prefill failed: {error}"))?;
            if report.all_finite != 1 {
                return Err(format!(
                    "the prefix prefill was not finite (layer mask {:#x})",
                    report.layer_finite
                ));
            }
        }
        Ok(())
    }

    /// One **four-rank** forward: every rank's model runs on its own thread,
    /// because the dense gather's and the head gather's rendezvous wait for all
    /// four. The returned wall is the fan-out's own elapsed time, which is the
    /// slowest rank's, and the counters are taken from that rank.
    fn sample_four_ranks(&mut self, meter: &dyn SampleMeter) -> Result<Duration, String> {
        assert!(self.models.len() > 1);
        assert!(!self.ids.is_empty());

        for model in self.models.iter_mut() {
            model
                .reset()
                .map_err(|error| format!("the reset failed: {error}"))?;
        }
        // The prefix is setup, so it is outside the timer and outside the
        // window: the same protocol the one-rank path uses.
        if self.past_tokens > 0 {
            self.prefill_prefix_four_ranks()?;
        }
        let ids = &self.ids;
        let start = meter.begin();
        let started = Instant::now();
        let reports = Self::forward_four_ranks(&mut self.models, ids)?;
        let elapsed = started.elapsed();
        // The wall is the slowest rank's: a four-rank step is only as fast as
        // its last member, and every rank agrees on the token, so the counters
        // of the slowest one are the honest per-token terms.
        Self::print_rank_reports(&reports);
        let slowest = reports
            .iter()
            .max_by_key(|(_, report)| report.elapsed_ns)
            .map(|(_, report)| *report)
            .ok_or_else(|| "no rank ran".to_owned())?;
        self.counters.push(Counters::from_forward(&slowest));
        meter.end(
            start,
            elapsed,
            SampleFacts {
                tokens: u64::from(slowest.tokens),
                engine_bytes: self
                    .slab_bytes
                    .map(|bytes| u64::from(slowest.cold_fetches).saturating_mul(bytes)),
            },
        );
        Ok(elapsed)
    }

    /// One line per rank's decode burst: the burst's own wall and the per-token
    /// terms that say where a step went — the tier's fetch terms, the MoE laps
    /// and the remainder, which is the rank's compute plus the hop wait its
    /// step's own wall carries (the core's `StepReport` does not separate them).
    fn print_decode_rank_reports(label: &str, reports: &[(u32, Counters)]) {
        for (rank, counters) in reports {
            let tokens = f64::from(counters.tokens.max(1));
            let burst_ms = counters.elapsed_ns as f64 / 1e6;
            let span_ms = counters.span_ns as f64 / 1e6;
            let bytes = counters.fetch_bytes as f64;
            let rate = if counters.span_ns == 0 {
                0.0
            } else {
                bytes / counters.span_ns as f64
            };
            eprintln!(
                "perfbench: {label} rank {rank}: burst {burst_ms:.1} ms = {:.3} ms/token, \
                 moe {:.3} ms/token, cold fetches {:.1}/token, fetch {:.3} GB at {rate:.2} GB/s \
                 over {span_ms:.3} ms span, assemble {:.3} ms, exposed {:.3} ms/token, \
                 overlapped {:.3} ms/token, hop {:.3} ms/token (move {:.3}, wait {:.3})",
                burst_ms / tokens,
                counters.moe_ns as f64 / 1e6 / tokens,
                counters.cold_fetches as f64 / tokens,
                bytes / 1e9,
                counters.assemble_ns as f64 / 1e6,
                counters.exposed_ns as f64 / 1e6 / tokens,
                counters.overlapped_ns as f64 / 1e6 / tokens,
                (counters.handoff_ns + counters.hop_wait_ns) as f64 / 1e6 / tokens,
                counters.handoff_ns as f64 / 1e6 / tokens,
                counters.hop_wait_ns as f64 / 1e6 / tokens,
            );
        }
    }

    /// The **relay**: what a decode step spends outside all four ranks' own
    /// forwards.
    ///
    /// A layer split is serial by data dependency — rank `r`'s forward waits
    /// for `r - 1`'s residual, so the slowest rank's own `forward` sum is the
    /// compute chain and `wall - that` is the **token boundary**: the tail's
    /// argmax hand-back, the id relay to the other three ranks, the next
    /// step's host uploads (positions, the embedding row), the FFI crossings,
    /// and every per-forward line the core prints. W13-DS §2.4 priced that term
    /// at **1.26 ms/token** on a 22.79 ms tree from a hand-subtracted pair of
    /// numbers; this line is the readout that re-measures it every burst.
    fn print_decode_relay(label: &str, wall: Duration, steps: u32, reports: &[(u32, Counters)]) {
        if steps == 0 || reports.is_empty() {
            return;
        }
        let tokens = f64::from(steps);
        let wall_ms = wall.as_secs_f64() * 1e3 / tokens;
        let slowest = reports
            .iter()
            .max_by_key(|(_, counters)| counters.elapsed_ns)
            .map(|(rank, counters)| (*rank, counters.elapsed_ns as f64 / 1e6 / tokens));
        let (rank, own_ms) = match slowest {
            Some(pair) => pair,
            None => return,
        };
        eprintln!(
            "perfbench: {label} relay: burst wall {wall_ms:.3} ms/token, slowest rank {rank} \
             own forward {own_ms:.3} ms/token, relay {:.3} ms/token ({:.1} % of the step)",
            wall_ms - own_ms,
            if wall_ms == 0.0 {
                0.0
            } else {
                100.0 * (wall_ms - own_ms) / wall_ms
            },
        );
    }

    /// One **four-rank decode burst** with its own meter window and its own
    /// counter line: the measured arm of `--scenario decode`.
    fn sample_four_ranks_decode(&mut self, meter: &dyn SampleMeter) -> Result<Duration, String> {
        assert!(self.models.len() > 1);
        assert!(!self.ids.is_empty());

        let (elapsed, reports) = self.four_rank_decode_burst(Some(meter))?;
        Self::print_decode_rank_reports("decode", &reports);
        Self::print_decode_relay("decode", elapsed, self.steps, &reports);
        // The wall is the slowest rank's: every rank walks the same chain, so
        // the rank that waited longest carries the burst's per-token terms.
        let slowest = reports
            .iter()
            .max_by_key(|(_, counters)| counters.elapsed_ns)
            .map(|(_, counters)| *counters)
            .ok_or_else(|| "no rank ran".to_owned())?;
        self.counters.push(slowest);
        Ok(elapsed)
    }

    /// **Prefill beside decode**: a warm decode burst, a chunked prefill of the
    /// other prompt on the same four ranks, then the same burst again. The
    /// second burst is the timed arm; the first is the control inside the same
    /// process, because the fetch pool survives a reset and it is what the
    /// prefill replaces.
    fn sample_four_ranks_decode_after_prefill(
        &mut self,
        meter: &dyn SampleMeter,
    ) -> Result<Duration, String> {
        assert!(self.models.len() > 1);
        assert!(!self.ids.is_empty());
        assert!(!self.ids_b.is_empty());
        assert!(self.prompt_tokens > 0);

        let (_, warm) = self.four_rank_decode_burst(None)?;
        Self::print_decode_rank_reports("warm", &warm);
        self.prefill_other_prompt()?;
        let (elapsed, post) = self.four_rank_decode_burst(Some(meter))?;
        Self::print_decode_rank_reports("post-prefill", &post);
        Self::print_decode_relay("post-prefill", elapsed, self.steps, &post);
        let slowest = post
            .iter()
            .max_by_key(|(_, counters)| counters.elapsed_ns)
            .map(|(_, counters)| *counters)
            .ok_or_else(|| "no rank ran".to_owned())?;
        self.counters.push(slowest);
        Ok(elapsed)
    }

    /// The other session's prompt, prefilled in the plan's own chunks by every
    /// rank together: `--ids-b` cycled to `--prompt-tokens`. Each chunk's tier
    /// line prints from the core, so the eviction it caused is on the record and
    /// not only its effect on the burst that follows.
    fn prefill_other_prompt(&mut self) -> Result<(), String> {
        assert!(self.models.len() > 1);
        assert!(!self.ids_b.is_empty());

        let chunk = Self::prefix_chunk(
            self.models[0]
                .prefill_limits()
                .map_err(|error| format!("the prefill limits are unavailable: {error}"))?
                .chunk_tokens_max,
        )?;
        let prompt = Self::cycled_prefix(self.prompt_tokens, &self.ids_b)?;
        assert_eq!(prompt.len(), self.prompt_tokens as usize);
        for part in prompt.chunks(chunk) {
            let reports = Self::forward_four_ranks(&mut self.models, part)?;
            Self::print_rank_reports(&reports);
        }
        Ok(())
    }

    /// One **four-rank decode burst**: a sequence opened on every rank, then
    /// `--steps` single-token steps taken in the order the token chain forces,
    /// the id each step appends broadcast from the rank that owns `lm_head`.
    ///
    /// `meter_window` is `Some` when the caller wants the efficiency sampler to
    /// bracket the burst: `--scenario decode` brackets its one burst, and
    /// `decode-after-prefill` brackets only the burst after the prefill.
    ///
    /// **Why a broadcast and not four independent bursts.** A four-rank step is
    /// one walk of the model spread over the ranks — rank `r` owns its layer
    /// range and hands the residual to `r + 1`, and the argmax the next step
    /// appends is the last stage's (`loaded.zig`'s `rankOwnsTail`) — so every
    /// rank walks the same id and rank `r + 1` cannot start a step before the
    /// tail has produced that step's id. That serial chain is what makes a
    /// layer-split decode one model pass per token, and it is why the burst's
    /// wall is the slowest rank's.
    ///
    /// **Setup stays outside the timer.** Every rank's reset and prompt prefill
    /// is opened before the start gate; the meter brackets the steps alone, and
    /// the harness times the host wall from the gate release to the last rank's
    /// join, which is the burst a client waits for.
    fn four_rank_decode_burst(
        &mut self,
        meter_window: Option<&dyn SampleMeter>,
    ) -> Result<(Duration, Vec<(u32, Counters)>), String> {
        assert!(self.models.len() > 1);
        assert!(!self.ids.is_empty());

        let steps = self.steps;
        let parties = self.models.len();
        // The rank whose report carries the id the next step appends: the last
        // stage of a layer split, and rank 0 on tp4, where the four vocabulary
        // bands are gathered into the whole row on every rank.
        let tail = match self.dense_mode {
            DenseModeArg::LayerSplit => parties - 1,
            DenseModeArg::Tp4 | DenseModeArg::Replica => 0,
        };
        for model in self.models.iter_mut() {
            model
                .reset()
                .map_err(|error| format!("the reset failed: {error}"))?;
        }
        let ids = self.ids.clone();
        // One token channel per rank, the tail the only sender: it is the one
        // rank whose report carries the id every rank's next step appends. Each
        // receiver is owned by its rank's thread, so a rank that dies disconnects
        // its channel and stops the tail instead of leaving it stepping a dead
        // pipeline.
        let mut token_pipes: Vec<(Sender<u32>, Option<Receiver<u32>>)> = (0..parties)
            .map(|_| channel::<u32>())
            .map(|(tx, rx)| (tx, Some(rx)))
            .collect();
        let (opened_tx, opened_rx) = channel::<Result<(), String>>();
        let mut go_pipes: Vec<(Sender<bool>, Option<Receiver<bool>>)> = (0..parties)
            .map(|_| channel::<bool>())
            .map(|(tx, rx)| (tx, Some(rx)))
            .collect();

        let (elapsed, reports) = std::thread::scope(
            |scope| -> Result<(Duration, Vec<(u32, Counters)>), String> {
                let handles: Vec<_> = self
                    .models
                    .iter_mut()
                    .enumerate()
                    .map(|(rank, model)| {
                        let lent = ThreadModel { model, rank };
                        let outboxes: Vec<Sender<u32>> = token_pipes
                            .iter()
                            .enumerate()
                            .filter(|(peer, _)| *peer != rank)
                            .map(|(_, (sender, _))| sender.clone())
                            .collect();
                        let wiring = DecodeWiring {
                            ids: &ids,
                            tail,
                            steps,
                            opened: opened_tx.clone(),
                            gate: go_pipes[rank].1.take().expect("one gate per rank"),
                            inbox: token_pipes[rank].1.take().expect("one receiver per rank"),
                            outboxes,
                        };
                        scope.spawn(move || lent.decode_burst(wiring))
                    })
                    .collect();
                // Every rank's prompt prefill is setup: the gate opens only once
                // all four have opened their sequence, and a failed one refuses
                // the burst rather than leaving the others waiting.
                let mut opened: Vec<Result<(), String>> = Vec::with_capacity(parties);
                for _ in 0..parties {
                    opened.push(opened_rx.recv().unwrap_or_else(|_| {
                        Err("a rank thread died before its sequence opened".to_owned())
                    }));
                }
                let launched = opened.iter().all(Result::is_ok);
                let window = match (launched, meter_window) {
                    (true, Some(meter)) => Some(meter.begin()),
                    _ => None,
                };
                let started = Instant::now();
                for (sender, _) in &go_pipes {
                    let _ = sender.send(launched);
                }
                let mut reports = Vec::with_capacity(parties);
                let mut failure: Option<String> = opened.into_iter().find_map(Result::err);
                for handle in handles {
                    match handle.join() {
                        Ok(Ok(report)) => reports.push(report),
                        Ok(Err(message)) => {
                            failure.get_or_insert(message);
                        }
                        Err(_) => {
                            failure.get_or_insert("a rank thread panicked".to_owned());
                        }
                    }
                }
                let elapsed = started.elapsed();
                if let (Some(start), Some(meter)) = (window, meter_window) {
                    meter.end(
                        start,
                        elapsed,
                        SampleFacts {
                            tokens: u64::from(steps),
                            // The step path exposes no byte counter yet; the
                            // column is absent, not zero.
                            engine_bytes: None,
                        },
                    );
                }
                match failure {
                    Some(message) => Err(message),
                    None => Ok((elapsed, reports)),
                }
            },
        )?;
        Ok((elapsed, reports))
    }
}

impl SampleSource for CheckpointScenario {
    fn study(&self) -> Option<ledger::Study> {
        Some(ledger::Study::of(self.study_source.clone(), &self.ids))
    }

    fn budget(&self) -> Option<ledger::Budget> {
        Some(self.declared_budget())
    }

    fn name(&self) -> &str {
        self.scenario.as_str()
    }

    fn prepare(&mut self) -> Result<(), String> {
        if self.scenario == Scenario::Copy {
            // No checkpoint and no model: the control measures the link with
            // the tier's own slab size on the rank this run drives.
            let session = DeviceSession::open(self.rank)
                .map_err(|error| format!("cannot open device {}: {error}", self.rank))?;
            self.devices = vec![session];
            return Ok(());
        }
        let Some(directory) = checkpoint_directory() else {
            return Err("INFERNO_MODEL_DIR must name a checkpoint directory with \
                 model.safetensors.index.json"
                .to_owned());
        };
        if std::env::var("INFERNO_SHARD_LOAD").as_deref() != Ok("1") {
            return Err(
                "set INFERNO_SHARD_LOAD=1 to copy the ~132 GB checkpoint across four ranks"
                    .to_owned(),
            );
        }
        if self.ids.is_empty() {
            return Err("the scenario needs at least one token id".to_owned());
        }

        let mut plan = Session::open(&directory, self.context)
            .map_err(|error| format!("cannot open the checkpoint plan: {error}"))?;
        let rank_count = plan.rank_count();
        let rank = usize::try_from(self.rank)
            .map_err(|_| format!("rank {} does not fit a usize", self.rank))?;
        if rank >= usize::try_from(rank_count).map_err(|_| "rank count does not fit a usize")? {
            return Err(format!(
                "rank {} is past the {rank_count} ranks the plan opened",
                self.rank
            ));
        }
        let mut devices: Vec<DeviceSession> = (0..rank_count)
            .map(DeviceSession::open)
            .collect::<Result<_, _>>()
            .map_err(|error| format!("cannot open a device session: {error}"))?;
        // The replica plan makes every non-expert tensor whole on the rank the
        // scenario samples, so one rank's forward is the model's forward; the
        // tensor-parallel plan splits `lm_head` and the GDN `out_proj` over all
        // four, so that run drives every rank and joins them.
        let mut options = LoadOptions::replica(self.context);
        options.dense_mode = self.dense_mode.mode();
        let load = load_with(&mut plan, &directory, &options, &mut devices)
            .map_err(|error| format!("the checkpoint load failed: {error}"))?;
        if self.dense_mode.ranks() > 1 {
            assert_eq!(0, self.rank, "a four-rank run drives rank 0's metrics");
            assert!(
                self.scenario == Scenario::Forward
                    || self.scenario == Scenario::Curve
                    || self.scenario == Scenario::Stream
                    || self.scenario == Scenario::Decode
                    || self.scenario == Scenario::DecodeAfterPrefill,
                "--dense-mode tp4/layer-split times a forward or a decode burst; the other \
                 scenarios are one rank's"
            );
        }
        // The panel's byte column needs the slab size, and the core owns it.
        // A missed lookup is a missing column, never an invented slab size.
        self.slab_bytes = plan
            .rank_plan(self.rank)
            .ok()
            .map(|rank_plan| rank_plan.slab_bytes)
            .filter(|bytes| *bytes > 0);
        let mut models: Vec<LoadedModel> = Vec::with_capacity(self.dense_mode.ranks());
        for (driven, device) in devices.iter_mut().take(self.dense_mode.ranks()).enumerate() {
            let rank_copies = load
                .ranks
                .get(driven)
                .ok_or_else(|| format!("rank {driven} was not loaded"))?
                .copies
                .clone();
            models.push(
                LoadedModel::open(&plan, device, driven as u32, &rank_copies)
                    .map_err(|error| format!("rank {driven} did not bind: {error}"))?,
            );
        }
        if models.len() > 1 {
            // The split's rendezvous (a gather for tp4, the residual handoff for
            // layer-split) waits for all four ranks, so the join is what makes
            // the split reachable at all.
            LoadedModel::connect_cluster(&mut models)
                .map_err(|error| format!("the four ranks did not join: {error}"))?;
        }

        self.plan = Some(plan);
        self.devices = devices;
        self.models = models;
        Ok(())
    }

    fn release(&mut self) {
        // The same order as the fields: the models borrow the sessions.
        self.models.clear();
        self.devices.clear();
        self.plan = None;
    }

    /// The plan's own per-device budget, so the watchdog consents to what the
    /// chunk needs rather than to a literal. `vram_bytes` is what the placement
    /// planned against for this rank (the pre-module free VRAM it saw), which is
    /// the number that makes a 448-token chunk legal at 15.9 GiB of a 16 GiB
    /// card. A plan that did not answer is a cap that falls back, never a zero.
    fn vram_requirement_bytes(&self) -> Option<u64> {
        let plan = self.plan.as_ref()?;
        let rank_plan = plan.rank_plan(self.rank).ok()?;
        Some(rank_plan.vram_bytes).filter(|bytes| *bytes > 0)
    }

    fn sample(&mut self, meter: &dyn SampleMeter) -> Result<Duration, String> {
        if self.scenario == Scenario::Copy {
            let start = meter.begin();
            let started = Instant::now();
            let report = self
                .devices
                .first_mut()
                .ok_or_else(|| "prepare did not open a device".to_owned())?
                .copy_baseline(SLAB_BYTES, 5)
                .map_err(|error| format!("the copy baseline failed: {error}"))?;
            let elapsed = started.elapsed();
            self.baselines.push(report);
            // The control moves bytes but produces no tokens: the per-token
            // columns are absent rather than divided by a fabricated count.
            meter.end(
                start,
                elapsed,
                SampleFacts {
                    tokens: 0,
                    engine_bytes: None,
                },
            );
            return Ok(elapsed);
        }
        if self.scenario == Scenario::Curve {
            return self.sample_curve(meter);
        }
        if self.scenario == Scenario::Stream {
            return self.sample_stream(meter);
        }
        if self.models.len() > 1 {
            return if self.scenario == Scenario::Decode {
                self.sample_four_ranks_decode(meter)
            } else if self.scenario == Scenario::DecodeAfterPrefill {
                self.sample_four_ranks_decode_after_prefill(meter)
            } else {
                self.sample_four_ranks(meter)
            };
        }
        let model = self
            .models
            .first_mut()
            .ok_or_else(|| "prepare was not called".to_owned())?;
        if self.scenario == Scenario::Decode {
            // Opening the sequence resets the caches and prefills the prompt:
            // both are setup, so both stay outside the timer and the window.
            let steps = self.steps;
            let mut sequence = model
                .sequence(&self.ids)
                .map_err(|error| format!("the decode prefill failed: {error}"))?;
            let mut token = sequence.open_report().next_token;
            let mut counters = Counters::default();
            let start = meter.begin();
            let started = Instant::now();
            for _ in 0..steps {
                let report = sequence
                    .step(token)
                    .map_err(|error| format!("decode step failed: {error}"))?;
                if report.all_finite != 1 {
                    return Err(format!(
                        "decode step was not finite (position {})",
                        report.position
                    ));
                }
                counters.add_step(&report);
                token = report.next_token;
            }
            let elapsed = started.elapsed();
            self.counters.push(counters);
            meter.end(
                start,
                elapsed,
                SampleFacts {
                    tokens: u64::from(steps),
                    // The step path exposes no byte counter yet; the column is
                    // absent, not zero.
                    engine_bytes: None,
                },
            );
            return Ok(elapsed);
        }

        model
            .reset()
            .map_err(|error| format!("the reset failed: {error}"))?;
        if self.past_tokens > 0 {
            Self::prefill_prefix(self.past_tokens, &self.ids, model)?;
        }
        let start = meter.begin();
        let started = Instant::now();
        let facts = match self.scenario {
            Scenario::Curve => {
                // The curve returns above, on its own path, and prints its own
                // per-chunk table; a curve that reached here would be a curve
                // with no chunks.
                return Err("the curve scenario does not drive this path".to_owned());
            }
            Scenario::Stream => {
                // The stream returns above, on its own path, and prints its own
                // per-chunk table.
                return Err("the stream scenario does not drive this path".to_owned());
            }
            Scenario::Copy => {
                // The copy scenario returned above; reaching here would mean it
                // had a model, which it does not.
                return Err("the copy scenario does not drive the model".to_owned());
            }
            Scenario::Forward => {
                let report = model
                    .forward_ids(&self.ids)
                    .map_err(|error| format!("forward failed: {error}"))?;
                if report.all_finite != 1 {
                    return Err(format!(
                        "forward was not finite (layer mask {:#x})",
                        report.layer_finite
                    ));
                }
                if report.tokens != self.ids.len() as u32 {
                    return Err(format!(
                        "forward reported {} tokens for {} ids",
                        report.tokens,
                        self.ids.len()
                    ));
                }
                self.counters.push(Counters::from_forward(&report));
                SampleFacts {
                    tokens: u64::from(report.tokens),
                    engine_bytes: self
                        .slab_bytes
                        .map(|bytes| u64::from(report.cold_fetches).saturating_mul(bytes)),
                }
            }
            Scenario::Moe => {
                let report = model
                    .run_moe(self.layer, &self.ids)
                    .map_err(|error| format!("MoE block failed: {error}"))?;
                if report.finite & 0xf != 0xf {
                    return Err(format!(
                        "MoE block was not finite (mask {:#x})",
                        report.finite
                    ));
                }
                // `cold_fetched` is this call's pool moves; the tier's
                // `cold_fetch_bytes` is cumulative across samples, so the byte
                // column is the per-call count times the slab size.
                SampleFacts {
                    tokens: u64::from(report.tokens),
                    engine_bytes: self
                        .slab_bytes
                        .map(|bytes| u64::from(report.cold_fetched).saturating_mul(bytes)),
                }
            }
            Scenario::Layer => {
                let report = model
                    .run_layer_total(self.layer, &self.ids)
                    .map_err(|error| format!("layer total failed: {error}"))?;
                if report.finite == 0 {
                    return Err("layer total was not finite".to_owned());
                }
                SampleFacts {
                    tokens: u64::from(report.tokens),
                    engine_bytes: None,
                }
            }
            Scenario::Decode => unreachable!("decode returned above"),
            Scenario::DecodeAfterPrefill => {
                unreachable!("decode-after-prefill returned above")
            }
        };
        let elapsed = started.elapsed();
        meter.end(start, elapsed, facts);
        Ok(elapsed)
    }

    fn notes(&self) -> Option<String> {
        if self.scenario == Scenario::Copy {
            if self.baselines.is_empty() {
                return None;
            }
            let one = median_of(&self.baselines, |b| b.one_stream_ns);
            let four = median_of(&self.baselines, |b| b.four_stream_ns);
            let bytes = self.baselines[0].bytes;
            let rate = |nanoseconds: u64| {
                if nanoseconds == 0 {
                    0.0
                } else {
                    bytes as f64 / nanoseconds as f64
                }
            };
            return Some(format!(
                "pure H2D of {bytes} B, median of {}: one stream {:.1} us ({:.2} GB/s), \
                 {} streams {:.1} us ({:.2} GB/s), ratio {:.2}x",
                self.baselines.len(),
                one as f64 / 1e3,
                rate(one),
                self.baselines[0].streams,
                four as f64 / 1e3,
                rate(four),
                if four == 0 {
                    0.0
                } else {
                    one as f64 / four as f64
                },
            ));
        }
        if self.counters.is_empty() {
            return None;
        }
        // Per-token terms: a prefill sample covers `tokens` and a decode sample
        // its `--steps` burst, so every field is divided by its own sample's
        // token count before the median. That is what makes the two scenarios
        // one table.
        let mut per_token = Vec::with_capacity(self.counters.len());
        for counters in &self.counters {
            let tokens = u64::from(counters.tokens.max(1));
            per_token.push(Counters {
                tokens: 1,
                cold_fetches: counters.cold_fetches,
                fetch_bytes: counters.fetch_bytes / tokens,
                fetch_ns: counters.fetch_ns / tokens,
                assemble_ns: counters.assemble_ns / tokens,
                span_ns: counters.span_ns / tokens,
                exposed_ns: counters.exposed_ns / tokens,
                overlapped_ns: counters.overlapped_ns / tokens,
                moe_ns: counters.moe_ns / tokens,
                elapsed_ns: counters.elapsed_ns / tokens,
                handoff_ns: counters.handoff_ns / tokens,
                hop_wait_ns: counters.hop_wait_ns / tokens,
            });
        }
        let fetches = median_of(&per_token, |c| u64::from(c.cold_fetches));
        let bytes = median_of(&per_token, |c| c.fetch_bytes);
        let span = median_of(&per_token, |c| c.span_ns);
        let exposed = median_of(&per_token, |c| c.exposed_ns);
        let overlapped = median_of(&per_token, |c| c.overlapped_ns);
        let assemble = median_of(&per_token, |c| c.assemble_ns);
        let fetch_ns = median_of(&per_token, |c| c.fetch_ns);
        let moe_ns = median_of(&per_token, |c| c.moe_ns);
        let elapsed = median_of(&per_token, |c| c.elapsed_ns);
        let handoff = median_of(&per_token, |c| c.handoff_ns);
        let hop_wait = median_of(&per_token, |c| c.hop_wait_ns);
        // The achieved fetch rate: the bytes the counters say moved over the
        // device-measured span, which includes the host assembly pipelined
        // into it. The pure copy rate is the `copy` scenario's number.
        let gb_s = if span > 0 {
            bytes as f64 / span as f64
        } else {
            0.0
        };
        let hidden = if span > 0 {
            100.0 * overlapped as f64 / span as f64
        } else {
            0.0
        };
        Some(format!(
            "per token (median of {} samples): {fetches} slabs, {:.1} MB moved, \
             fetch span {:.1} ms ({gb_s:.2} GB/s achieved), exposed {:.1} ms, \
             overlapped {:.1} ms ({hidden:.0}% of the span); host assembly {:.1} ms \
             of the tier's {:.1} ms wall fetch; MoE lap {:.1} ms; whole forward {:.1} ms; \
             residual hop {:.1} ms ({:.1} ms of it waiting)",
            self.counters.len(),
            bytes as f64 / 1e6,
            span as f64 / 1e6,
            exposed as f64 / 1e6,
            overlapped as f64 / 1e6,
            assemble as f64 / 1e6,
            fetch_ns as f64 / 1e6,
            moe_ns as f64 / 1e6,
            elapsed as f64 / 1e6,
            handoff as f64 / 1e6,
            hop_wait as f64 / 1e6,
        ))
    }
}

/// The median of one counter over the samples; zero when there are none.
fn median_of<T>(samples: &[T], field: impl Fn(&T) -> u64) -> u64 {
    let mut values: Vec<u64> = samples.iter().map(field).collect();
    median_u64(&mut values)
}

/// The median of a non-empty slice, sorting it in place. `u64` because every
/// field it summarises is a count or a nanosecond span.
fn median_u64(values: &mut [u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    values[values.len() / 2]
}

/// GiB as bytes, refusing a value that is not a positive finite number.
fn gib_to_bytes(value: f64, name: &str) -> Result<u64, String> {
    if !value.is_finite() || value <= 0.0 {
        return Err(format!("--{name} must be a positive finite number"));
    }
    let bytes = value * 1024.0 * 1024.0 * 1024.0;
    if bytes > u64::MAX as f64 {
        return Err(format!("--{name} does not fit a u64"));
    }
    Ok(bytes as u64)
}
