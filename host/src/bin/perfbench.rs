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
//! * `forward` — one `LoadedModel::forward_ids` over `--ids`.
//! * `moe` — one `LoadedModel::run_moe` for `--layer`.
//! * `layer` — one `LoadedModel::run_layer_total` for `--layer`.
//!
//! Each sample resets the model first, outside the timer, so a sample is one
//! independent call rather than the continuation of the previous one.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, ValueEnum};
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};
use inferno_host::perf::local::LocalEnvironment;
use inferno_host::perf::{
    EXIT_NOT_REPORTED, Harness, MemoryCaps, Outcome, PerfPaths, RunConfig, SampleSource,
};

/// One expert slab's image bytes (the checkpoint's twelve records), the unit
/// every fetch number in this lane is quoted per. It is the copy baseline's
/// transfer size for the same reason: like compared with like.
const SLAB_BYTES: u64 = 2_768_384;

/// The published trace's first sixteen ids, the prompt the real decode tests
/// use. Keeping the scenario's input fixed is what makes two runs comparable.
const DEFAULT_IDS: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

/// The three public entry points the harness can time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Scenario {
    /// One whole forward over `--ids`: a prefill chunk when `--ids` is long.
    Forward,
    /// One routed MoE block for `--layer`.
    Moe,
    /// One composed decoder layer for `--layer`.
    Layer,
    /// One decode step: reset, prefill `--ids` (untimed), then append one token
    /// and time that forward. The prefill makes every sample the same shape, so
    /// the median is "one token at position `ids.len()`, with the pool the
    /// prompt left behind" — the unit the decode target is quoted in.
    Decode,
    /// The transport control: one slab of pure host-to-device copy on one
    /// stream and on four, no checkpoint and no engine. It is the rate the
    /// fetch numbers are divided by.
    Copy,
}

impl Scenario {
    fn as_str(self) -> &'static str {
        match self {
            Scenario::Forward => "forward",
            Scenario::Moe => "moe",
            Scenario::Layer => "layer",
            Scenario::Decode => "decode",
            Scenario::Copy => "copy",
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
    /// Rank to drive (rank r drives device r).
    #[arg(long, default_value_t = 0)]
    rank: u32,
    /// Context the plan is sized for.
    #[arg(long, default_value_t = 4096, value_name = "N")]
    context: u32,
    /// Token ids for the scenario, comma separated. Defaults to the published
    /// trace's first sixteen.
    #[arg(long, value_delimiter = ',', value_name = "ID,ID,...")]
    ids: Vec<u32>,
    /// RSS cap in GiB. A breach kills the run.
    #[arg(long, default_value_t = 56.0)]
    rss_cap_gib: f64,
    /// Per-device VRAM cap in GiB. A breach kills the run.
    #[arg(long, default_value_t = 15.5)]
    vram_cap_gib: f64,
    /// Watchdog poll interval in milliseconds.
    #[arg(long, default_value_t = 1000)]
    poll_ms: u64,
    /// Directory for `gpu.lock` and `ledger.jsonl`.
    #[arg(long, default_value = ".agents/perf", value_name = "DIR")]
    perf_dir: PathBuf,
}

fn main() -> ExitCode {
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
            vram_bytes: gib_to_bytes(cli.vram_cap_gib, "vram-cap-gib")?,
        },
        poll_interval: Duration::from_millis(cli.poll_ms.max(1)),
        // A cap breach is a kill, not a warning: the watchdog thread writes its
        // killed ledger line and exits before the in-flight sample can continue.
        exit_on_breach: true,
    };
    config.validate().map_err(|error| error.to_string())?;

    let ids = if cli.ids.is_empty() {
        DEFAULT_IDS.to_vec()
    } else {
        cli.ids.clone()
    };
    if cli.scenario != Scenario::Forward && ids.is_empty() {
        return Err("the scenario needs at least one token id".to_owned());
    }

    let environment = LocalEnvironment::discover()?;
    let harness = Harness::new(
        PerfPaths::new(cli.perf_dir.clone()),
        config.clone(),
        Box::new(environment.clone()),
        Arc::new(environment),
    );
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
    println!("ledger: {}", report.ledger_path.display());
    if let Some(notes) = report.record.notes.as_deref() {
        println!("{}", report.record.scenario);
        println!("  {notes}");
    }
    Ok(report.exit_code())
}

/// The real checkpoint, opened once and sampled through the public ABI.
struct CheckpointScenario {
    /// Dropped first: the model borrows the sessions below it.
    model: Option<LoadedModel>,
    devices: Vec<DeviceSession>,
    plan: Option<Session>,
    scenario: Scenario,
    ids: Vec<u32>,
    layer: u32,
    rank: u32,
    context: u32,
    /// The fetch attribution each sample's own report carried, in sample order.
    counters: Vec<Counters>,
    /// The transport control's per-sample reports (`--scenario copy`).
    baselines: Vec<inferno_host::load::CopyBaseline>,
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
        }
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
        }
    }
}

impl CheckpointScenario {
    fn new(cli: &Cli, ids: Vec<u32>) -> CheckpointScenario {
        CheckpointScenario {
            model: None,
            devices: Vec::new(),
            plan: None,
            scenario: cli.scenario,
            ids,
            layer: cli.layer,
            rank: cli.rank,
            context: cli.context,
            counters: Vec::new(),
            baselines: Vec::new(),
        }
    }
}

impl SampleSource for CheckpointScenario {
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
        // scenario samples, so one rank's forward is the model's forward.
        let load = load_with(
            &mut plan,
            &directory,
            &LoadOptions::replica(self.context),
            &mut devices,
        )
        .map_err(|error| format!("the checkpoint load failed: {error}"))?;
        let copies = load
            .ranks
            .get(rank)
            .ok_or_else(|| format!("rank {} was not loaded", self.rank))?
            .copies
            .clone();
        let model = LoadedModel::open(&plan, &mut devices[rank], self.rank, &copies)
            .map_err(|error| format!("the loaded model did not bind: {error}"))?;

        self.plan = Some(plan);
        self.devices = devices;
        self.model = Some(model);
        Ok(())
    }

    fn release(&mut self) {
        // The same order as the fields: the model borrows the sessions.
        self.model = None;
        self.devices.clear();
        self.plan = None;
    }

    fn sample(&mut self) -> Result<Duration, String> {
        if self.scenario == Scenario::Copy {
            let started = Instant::now();
            let report = self
                .devices
                .first_mut()
                .ok_or_else(|| "prepare did not open a device".to_owned())?
                .copy_baseline(SLAB_BYTES, 5)
                .map_err(|error| format!("the copy baseline failed: {error}"))?;
            self.baselines.push(report);
            return Ok(started.elapsed());
        }
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| "prepare was not called".to_owned())?;
        model
            .reset()
            .map_err(|error| format!("the reset failed: {error}"))?;
        let started = Instant::now();
        match self.scenario {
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
            }
            Scenario::Layer => {
                let report = model
                    .run_layer_total(self.layer, &self.ids)
                    .map_err(|error| format!("layer total failed: {error}"))?;
                if report.finite == 0 {
                    return Err("layer total was not finite".to_owned());
                }
            }
            Scenario::Decode => {
                // The prefill is outside the timer on purpose: it is the shape
                // that fills the expert pool, and every sample must start from
                // the same one. The step is the token the decode target counts.
                let mut sequence = model
                    .sequence(&self.ids)
                    .map_err(|error| format!("the prompt did not prefill: {error}"))?;
                let next = sequence.open_report().next_token;
                let started = Instant::now();
                let report = sequence
                    .step(next)
                    .map_err(|error| format!("the decode step failed: {error}"))?;
                let elapsed = started.elapsed();
                if report.all_finite != 1 {
                    return Err(format!(
                        "the decode step was not finite (layer mask {:#x})",
                        report.layer_finite
                    ));
                }
                self.counters.push(Counters::from_step(&report));
                return Ok(elapsed);
            }
        }
        Ok(started.elapsed())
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
        // Per-token terms: a prefill sample covers `tokens`, a decode sample
        // one, so every field is divided by its own sample's token count before
        // the median. That is what makes the two scenarios one table.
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
             of the tier's {:.1} ms wall fetch; MoE lap {:.1} ms; whole forward {:.1} ms",
            self.counters.len(),
            bytes as f64 / 1e6,
            span as f64 / 1e6,
            exposed as f64 / 1e6,
            overlapped as f64 / 1e6,
            assemble as f64 / 1e6,
            fetch_ns as f64 / 1e6,
            moe_ns as f64 / 1e6,
            elapsed as f64 / 1e6,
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
