//! Efficiency metrics: what a timed sample *cost*, not only how long it took
//! (I-067).
//!
//! Wall time is a lossy measure of a change. Four lanes in this campaign
//! produced a collapsed span with a flat wall (fence waits, finiteness checks,
//! bounces, per-slot events), and wall time alone cannot tell "we removed an
//! overlapped term" from "nothing happened". A change that moves fewer bytes or
//! fewer joules per token at the same wall time is a real win; this module makes
//! it visible.
//!
//! # What one sample carries
//!
//! Every measured sample gets a **panel**, integrated over exactly the window
//! that sample's own stopwatch covered:
//!
//! * **energy** — the GPU's cumulative counter
//!   (`nvmlDeviceGetTotalEnergyConsumption`, exact, no sampling) delimited by
//!   the window's two bracket reads, and the CPU package counter
//!   (`/sys/class/powercap/intel-rapl:0/energy_uj`) delimited the same way. The
//!   panel reports J/token for GPU, CPU and total.
//! * **power** — average from the exact energy delta over the timed duration,
//!   peak from the 10 Hz readings that fell inside the window.
//! * **utilisation** — SM and memory controller, mean and max over the window.
//! * **clocks** — mean SM and memory clock, pstate histogram and the union of
//!   the throttle reasons observed.
//! * **device memory** — used at the start and end of the window and the peak
//!   over it (the watchdog's 1 Hz `peak_vram_bytes` is a separate, coarser
//!   instrument and stays).
//! * **derived** — J/token, bytes/token, achieved bytes/s, % of the measured
//!   427 GB/s HBM roofline, % of the measured 6.73 GiB/s PCIe link, and an
//!   SM-utilisation × time "GPU-busy" integral.
//!
//!   The byte counter is the engine's own **cold-slab fetch traffic** — the
//!   bytes a scenario can count — so the link percentage is the meaningful
//!   ceiling and the roofline percentage is the cross-check the issue asks for.
//!   The panel does not claim to measure device-local HBM traffic: no NVML
//!   counter reports that, and saying so would need a profiler.
//!
//! [`spread`](super::summary::spread) turns the per-sample values into
//! median/p10/p90 with the same six-sample minimum as a timing; a run with
//! fewer than [`MIN_SAMPLES`] windows reports no panel column and says why.
//!
//! # Why the readers are split
//!
//! On this driver `nvmlDeviceGetTotalEnergyConsumption` costs 2-5 ms per call
//! (2.35 ms measured from Python, 4.7 ms for a whole bracket — two reads — from
//! the live test), while power, utilisation, clocks, pstate, throttle reasons
//! and used memory together cost about 18 µs. So the cumulative counter is read
//! **only at the window bounds**, outside the timed region, and the 10 Hz thread
//! reads the cheap set. A sampler that owned both would put milliseconds of
//! management traffic inside every 100 ms window; this one does not.
//!
//! The price is a boundary: the counter query's own latency means a window's
//! energy is delimited to within that latency, which is 0.17 % of a 2.8 s
//! prefill sample and 4.7 % of a 100 ms decode sample. The summary reports the
//! bracket's measured cost next to every panel, so the reader can see it; the
//! timed duration itself is the source's stopwatch and is unaffected.
//!
//! # The counter is exact, but reading it is not free
//!
//! Measured on this box (2026-12-02, device 1 idle): unpolled, the counter
//! advances 3.31 W while the power sensor reports 3.30 W. Polling only the
//! counter raises the apparent draw to 4.43 W at 1 Hz, 6.51 W at 5 Hz, 10.11 W
//! at 10 Hz and 13.04 W at 20 Hz — while the power sensor stays at 3.3 W and
//! the SM clock stays at 495 MHz. So the *act of reading* adds roughly
//! 0.2-0.7 J per call to the counter (0.5-0.7 J above 1 Hz; a ten-read burst
//! added 0.15 J each). It is counter bookkeeping, not board power.
//!
//! This is why the 10 Hz thread reads the counter **never**: a 10 Hz
//! cumulative-energy sampler would triple an idle device's apparent energy.
//! The panel reads it twice per window, and that additive cost (of order
//! 0.5-1.5 J) is inside every window's energy: under 1 % of a 200 J prefill
//! window and a few per cent of a 100 ms decode window. `avg_power_w` beside
//! `sampled_mean_power_w` is where the reader sees it; the panel reports the
//! instrument's cost rather than silently subtracting a fudge factor.
//!
//! # The sampler never perturbs
//!
//! * **NVML directly**, never `nvidia-smi`: a subprocess costs 50-100 ms per
//!   call and would be the loudest thing in the measurement.
//! * **No stream, no synchronisation, no CUDA context.** Every call here is a
//!   management query; the module holds no stream and issues no work.
//! * **Nothing is allocated per reading.** The history is a `VecDeque`
//!   preallocated to [`HISTORY`] and the window accumulator is a fixed-size
//!   struct, so a 10 Hz thread over a two-minute run does no allocator work.
//! * **The sampler's own cost is measured and reported** — mean and max
//!   microseconds per read, separately for the 10 Hz reads and the two window
//!   brackets — so nobody has to trust the claim.
//!
//! # Unavailability is reported, never zeroed
//!
//! A missing library, a driver without the energy counter, or a package counter
//! this user may not read (this box's `energy_uj` is mode `0400 root`) produces
//! a named reason in the summary. It does not produce a zero: a panel that
//! reads 0 J when the counter is unreadable is decoration.
//!
//! # An unavailable field is `n/a`, never a refusal
//!
//! Every column here is **auxiliary telemetry**, so a field the box cannot
//! answer is reported and not enforced: the reason stays in
//! [`EfficiencySummary::unavailable_fields`], the column is named by
//! [`EfficiencySummary::unavailable_columns`], the printed block shows `n/a`
//! where the number would be and says which columns those are above the
//! numbers, and the run still reports its wall. The wall and the samples behind
//! it are the measurement; the energy columns are what make it visible.
//!
//! The distinction earns its paragraph. After the 2026-12-03 reboot, kernel
//! 7.0.0-48 made RAPL's `energy_uj` root-only (`-r-------- root root`, the
//! PLATYPUS hardening), so every arm's CPU and total energy columns went
//! absent - while the GPU counter answered and the wall was measured in full.
//! Printing `cpu_energy_j: 0 finite value(s)` beside an eighteen-second wall
//! made a complete engine result read like a broken run, and the only way to a
//! quotable block was an operator `chmod`. Nothing in this module may decide a
//! run's outcome: what refuses belongs to the harness, and what it refuses is a
//! missing **wall** - too few samples, a `void`, a killed run - never a missing
//! counter.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::summary::{MIN_SAMPLES, Spread, spread};

/// The default interval between the sampler's cheap reads: 10 Hz, as I-067
/// specifies. Fast enough to catch the peak of a 30 ms decode burst over a
/// multi-step window, slow enough that the read cost is noise.
pub const SAMPLE_INTERVAL: Duration = Duration::from_millis(100);

/// The fastest interval the sampler will run at. A caller asking for a tighter
/// one gets this: below 10 Hz × 10 the management traffic is no longer noise.
pub const MIN_SAMPLE_INTERVAL: Duration = Duration::from_millis(10);

/// Readings the history keeps: 1024 at 10 Hz is 102.4 s. A window uses the
/// readings that fall inside it, so a short sample still gets its share and a
/// long one is not truncated before the end.
pub const HISTORY: usize = 1024;

/// NVML's performance states are 0 (fastest) through 15.
pub const PSTATE_STATES: usize = 16;

/// The measured HBM roofline from the I-002 probe: 397.5 GiB/s = 427 GB/s of
/// device-local traffic (`THEORY.md` §1, median of 6). The derived percentage
/// uses decimal GB, which is the unit the roofline is quoted in.
pub const HBM_ROOFLINE_BYTES_PER_SECOND: f64 = 427.0e9;

/// The measured per-GPU host→device link from the I-002 probe: 6.73 GiB/s
/// (`THEORY.md` §1), i.e. 91.7 % of a Gen4 x4's raw rate. The engine's own byte
/// counter is cold-slab fetch traffic, so this is the ceiling it actually
/// streams against.
pub const PCIE_LINK_BYTES_PER_SECOND: f64 = 6.73 * (1u64 << 30) as f64;

/// One tick of the NVML cumulative energy counter, in joules: the counter is
/// millijoules, so each window's delta carries at most half a tick of
/// quantisation, and the audit states the whole-run bound.
pub const ENERGY_COUNTER_RESOLUTION_J: f64 = 1e-3;

/// How much of a run's energy may be spent outside the timed windows before the
/// audit stops calling the samples "the run". This is a reporting threshold,
/// not a gate: a decode scenario that prefills between samples is *expected* to
/// exceed it, and so is a run whose windows are short enough that the panel's
/// own bracket reads are a visible share. The audit then says so instead of
/// hiding the gap.
pub const RUN_GAP_TOLERANCE: f64 = 0.02;

/// What one sample moved, for the derived per-token columns.
///
/// The scenario supplies this because only it knows what the sample did: a
/// forward covers `ids.len()` tokens and its cold fetches move one slab each; a
/// decode sample covers its step count and exposes no byte counter. Zeros are
/// not invented for a missing counter — `engine_bytes` is `None`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SampleFacts {
    /// Tokens the timed work covered.
    pub tokens: u64,
    /// Bytes the engine counted for this sample, when the scenario has a byte
    /// counter (cold-slab fetches, today).
    pub engine_bytes: Option<u64>,
}

/// One cheap reading: everything the 10 Hz thread takes, plus the CPU package
/// counter. The GPU's cumulative energy counter is deliberately absent — it is
/// read at the window bounds only (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EfficiencyReading {
    /// When the reading was taken.
    pub at: Instant,
    /// Instantaneous board power in milliwatts.
    pub power_mw: u32,
    /// SM utilisation over the driver's last sampling period, percent.
    pub sm_util_pct: u32,
    /// Memory-controller utilisation, percent.
    pub mem_util_pct: u32,
    /// Current SM clock, MHz.
    pub sm_clock_mhz: u32,
    /// Current memory clock, MHz.
    pub mem_clock_mhz: u32,
    /// Performance state, 0 (fastest) through 15.
    pub pstate: u32,
    /// `nvmlDeviceGetCurrentClocksThrottleReasons` bitmask.
    pub throttle_reasons: u64,
    /// Device memory in use, bytes.
    pub vram_used_bytes: u64,
    /// The CPU package counter, microjoules, when it is readable.
    pub cpu_energy_uj: Option<u64>,
    /// The CPU counter's wrap point (`max_energy_range_uj`), when it is
    /// readable.
    pub cpu_wrap_uj: Option<u64>,
}

/// The counters this module reads. One implementation is NVML plus RAPL
/// ([`NvmlSource`]); the tests substitute a scripted one.
///
/// `read` and `energy_mj` are split so the 10 Hz thread never pays for the
/// cumulative counter. An implementation must not touch a stream, a context or
/// a kernel.
pub trait EfficiencySource: Send {
    /// The CUDA device index this source belongs to.
    fn device_index(&self) -> u32;

    /// The device's marketing name, for the summary.
    fn device_name(&self) -> &str;

    /// The cheap set: power, utilisation, clocks, pstate, throttle reasons,
    /// used memory and the CPU package counter.
    fn read(&mut self) -> Result<EfficiencyReading, String>;

    /// The GPU's cumulative energy counter, in millijoules.
    fn energy_mj(&mut self) -> Result<u64, String>;

    /// Why the CPU package counter is unavailable, if it is. `None` means the
    /// counter opened and has read successfully so far.
    fn cpu_energy_unavailable(&self) -> Option<String>;

    /// A second handle to the same device, for the window brackets.
    ///
    /// The sampler keeps its 10 Hz reads and its window brackets on separate
    /// handles so a management query that blocks cannot delay a bracket. That
    /// is not hypothetical: on this box a power-state transition blocked one
    /// `read` for 356 ms, and a bracket waiting behind it would have read the
    /// energy counter that much after the timed window ended.
    fn duplicate(&mut self) -> Result<Box<dyn EfficiencySource>, String>;
}

/// The panel for one timed sample. Every energy value is integrated over the
/// sample's own window; every mean is over the readings inside it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EfficiencySample {
    /// The timed duration the source's stopwatch reported, seconds.
    pub duration_s: f64,
    /// Cheap readings that fell inside the window, including the two brackets.
    pub readings: u32,
    /// GPU energy from the cumulative counter delta, joules.
    pub gpu_energy_j: f64,
    /// CPU package energy from the RAPL counter delta, joules.
    pub cpu_energy_j: Option<f64>,
    /// GPU + CPU, when the CPU counter was readable.
    pub total_energy_j: Option<f64>,
    /// Average GPU power: energy over the timed duration, watts. This is the
    /// counter's answer and includes its per-read bookkeeping; compare
    /// [`Self::sampled_mean_power_w`] to see that cost.
    pub avg_power_w: f64,
    /// Mean of the 10 Hz power readings in the window, watts. Compare with
    /// [`Self::avg_power_w`]: the counter is the exact instrument, and this is
    /// the sampled shape. They agree under load; the counter's per-read
    /// bookkeeping cost is what separates them on a short or idle window.
    pub sampled_mean_power_w: Option<f64>,
    /// Peak instantaneous GPU power over the window's readings, watts.
    pub peak_power_w: Option<f64>,
    /// Mean SM utilisation, percent.
    pub sm_util_mean_pct: Option<f64>,
    /// Max SM utilisation, percent.
    pub sm_util_max_pct: Option<f64>,
    /// Mean memory-controller utilisation, percent.
    pub mem_util_mean_pct: Option<f64>,
    /// Max memory-controller utilisation, percent.
    pub mem_util_max_pct: Option<f64>,
    /// Mean SM clock, MHz.
    pub sm_clock_mean_mhz: Option<f64>,
    /// Mean memory clock, MHz.
    pub mem_clock_mean_mhz: Option<f64>,
    /// The most frequent pstate in the window (the lowest on a tie).
    pub pstate_mode: Option<u32>,
    /// Readings per pstate in the window.
    pub pstate_histogram: [u32; PSTATE_STATES],
    /// Union of the throttle-reason bits observed in the window.
    pub throttle_reasons: u64,
    /// Device memory used at the window's start, bytes.
    pub vram_start_bytes: u64,
    /// Device memory used at the window's end, bytes.
    pub vram_end_bytes: u64,
    /// Peak device memory used over the window, bytes.
    pub vram_peak_bytes: u64,
    /// Tokens the sample covered, from [`SampleFacts`].
    pub tokens: u64,
    /// Bytes the engine counted for the sample, when it has a counter.
    pub engine_bytes: Option<u64>,
    /// GPU joules per token.
    pub gpu_j_per_token: Option<f64>,
    /// CPU joules per token.
    pub cpu_j_per_token: Option<f64>,
    /// Total joules per token.
    pub total_j_per_token: Option<f64>,
    /// Engine bytes per token.
    pub bytes_per_token: Option<f64>,
    /// Achieved engine bytes per second over the timed duration.
    pub achieved_bytes_per_second: Option<f64>,
    /// Achieved bytes/s as a percentage of the measured HBM roofline.
    pub pct_of_hbm_roofline: Option<f64>,
    /// Achieved bytes/s as a percentage of the measured PCIe link.
    pub pct_of_pcie_link: Option<f64>,
    /// SM utilisation × time: the crude GPU-busy integral, in seconds.
    pub gpu_busy_seconds: Option<f64>,
}

/// The start bracket of a window. The source obtains one from
/// [`SampleMeter::begin`] and hands it back at [`SampleMeter::end`]; its fields
/// are private because only the meter can read the counters it holds.
pub struct WindowStart {
    at: Instant,
    bracket: Option<Bracket>,
}

impl WindowStart {
    /// A start with no counters. The window it closes carries no panel, which
    /// is what a meter without counters — the no-op meter — must produce.
    pub fn unbracketed() -> WindowStart {
        WindowStart {
            at: Instant::now(),
            bracket: None,
        }
    }
}

impl std::fmt::Debug for WindowStart {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WindowStart")
            .field("at", &self.at)
            .field("bracketed", &self.bracket.is_some())
            .finish()
    }
}

/// The meter a [`SampleSource`](super::harness::SampleSource) brackets its own
/// timer with.
///
/// The source — not the harness — owns the timer, because a sample's reset or
/// setup must stay outside it. The same is true of the panel: the source calls
/// [`begin`](SampleMeter::begin) immediately before it starts its stopwatch and
/// [`end`](SampleMeter::end) immediately after it stops, so the energy window is
/// the timed region and not the setup around it.
pub trait SampleMeter: Send + Sync {
    /// Opens a window. A meter that cannot read its counters returns a bracket
    /// that produces no panel.
    fn begin(&self) -> WindowStart;

    /// Closes the window with the stopwatch's own duration and what the sample
    /// moved. The panel is stored in the meter and summarised at the end of the
    /// run.
    fn end(&self, start: WindowStart, elapsed: Duration, facts: SampleFacts);

    /// Opens the run-level energy bracket, before the first measured sample.
    fn begin_run(&self) {}

    /// Closes the run-level energy bracket, after the last measured sample.
    fn end_run(&self) {}

    /// The panel summary, or `None` for a meter that never produces one.
    fn summary(&self) -> Option<EfficiencySummary> {
        None
    }
}

/// One end of a window: the cumulative GPU counter and the cheap reading taken
/// at that instant.
#[derive(Debug, Clone, Copy)]
struct Bracket {
    energy_mj: u64,
    reading: EfficiencyReading,
}

/// A closed window: both brackets and the stopwatch's duration.
#[derive(Debug, Clone, Copy)]
struct Window {
    start_at: Instant,
    start: Bracket,
    end_at: Instant,
    end: Bracket,
    elapsed_s: f64,
}

/// Running sums over the readings inside one window. Fixed size: a reading
/// updates it in place and allocates nothing.
#[derive(Debug, Default, Clone, Copy)]
struct WindowAccum {
    readings: u32,
    power_sum_mw: u64,
    power_max_mw: u32,
    sm_util_sum_pct: u64,
    sm_util_max_pct: u32,
    mem_util_sum_pct: u64,
    mem_util_max_pct: u32,
    sm_clock_sum_mhz: u64,
    mem_clock_sum_mhz: u64,
    pstate_histogram: [u32; PSTATE_STATES],
    throttle_reasons: u64,
    vram_peak_bytes: u64,
}

impl WindowAccum {
    fn add(&mut self, reading: &EfficiencyReading) {
        self.readings = self.readings.saturating_add(1);
        self.power_sum_mw = self
            .power_sum_mw
            .saturating_add(u64::from(reading.power_mw));
        self.power_max_mw = self.power_max_mw.max(reading.power_mw);
        self.sm_util_sum_pct = self
            .sm_util_sum_pct
            .saturating_add(u64::from(reading.sm_util_pct));
        self.sm_util_max_pct = self.sm_util_max_pct.max(reading.sm_util_pct);
        self.mem_util_sum_pct = self
            .mem_util_sum_pct
            .saturating_add(u64::from(reading.mem_util_pct));
        self.mem_util_max_pct = self.mem_util_max_pct.max(reading.mem_util_pct);
        self.sm_clock_sum_mhz = self
            .sm_clock_sum_mhz
            .saturating_add(u64::from(reading.sm_clock_mhz));
        self.mem_clock_sum_mhz = self
            .mem_clock_sum_mhz
            .saturating_add(u64::from(reading.mem_clock_mhz));
        self.throttle_reasons |= reading.throttle_reasons;
        self.vram_peak_bytes = self.vram_peak_bytes.max(reading.vram_used_bytes);
        let pstate = reading.pstate as usize;
        if pstate < PSTATE_STATES {
            self.pstate_histogram[pstate] = self.pstate_histogram[pstate].saturating_add(1);
        }
    }

    fn peak_power_w(&self) -> Option<f64> {
        if self.readings == 0 {
            None
        } else {
            Some(f64::from(self.power_max_mw) / 1000.0)
        }
    }
}

/// A delta of two counter readings that may have wrapped once.
///
/// `wrap` is the counter's modulus when it is known (`u64::MAX` for the GPU
/// counter, which does not wrap in any run) and the RAPL `max_energy_range_uj`
/// for the package counter, which wraps every ~15 minutes at this box's power.
fn counter_delta(start: u64, end: u64, wrap: u64) -> u64 {
    if end >= start {
        end - start
    } else {
        end.saturating_add(wrap.saturating_sub(start))
    }
}

/// The mean of a running sum, or `None` for an empty window.
fn mean(sum: u64, count: u32) -> Option<f64> {
    if count == 0 {
        None
    } else {
        Some(sum as f64 / f64::from(count))
    }
}

/// `value / count`, or `None` when the sample moved no tokens.
fn per(value: f64, count: u64) -> Option<f64> {
    if count == 0 {
        None
    } else {
        Some(value / count as f64)
    }
}

/// The most frequent pstate, lowest state on a tie, or `None` for no readings.
fn pstate_mode(histogram: &[u32; PSTATE_STATES]) -> Option<u32> {
    let mut best: Option<(usize, u32)> = None;
    for (state, count) in histogram.iter().enumerate() {
        if *count == 0 {
            continue;
        }
        if let Some((_, best_count)) = best
            && best_count >= *count
        {
            continue;
        }
        best = Some((state, *count));
    }
    best.map(|(state, _)| state as u32)
}

/// Builds one window's panel. Pure: the readings are supplied, so the
/// arithmetic is testable without a GPU.
fn integrate(
    window: &Window,
    history: &VecDeque<EfficiencyReading>,
    facts: SampleFacts,
) -> EfficiencySample {
    let mut accum = WindowAccum::default();
    // The brackets are not in the history: they are the window's own edges and
    // are counted exactly once here.
    accum.add(&window.start.reading);
    accum.add(&window.end.reading);
    for reading in history {
        if reading.at >= window.start_at && reading.at <= window.end_at {
            accum.add(reading);
        }
    }

    let gpu_energy_j =
        counter_delta(window.start.energy_mj, window.end.energy_mj, u64::MAX) as f64 / 1000.0;
    let cpu_energy_j = match (
        window.start.reading.cpu_energy_uj,
        window.end.reading.cpu_energy_uj,
    ) {
        (Some(start), Some(end)) => {
            let wrap = window.start.reading.cpu_wrap_uj.unwrap_or(u64::MAX);
            Some(counter_delta(start, end, wrap) as f64 / 1_000_000.0)
        }
        _ => None,
    };
    let total_energy_j = cpu_energy_j.map(|cpu| gpu_energy_j + cpu);

    let duration_s = window.elapsed_s;
    let avg_power_w = if duration_s > 0.0 {
        gpu_energy_j / duration_s
    } else {
        0.0
    };
    let achieved_bytes_per_second = facts.engine_bytes.and_then(|bytes| {
        if duration_s > 0.0 {
            Some(bytes as f64 / duration_s)
        } else {
            None
        }
    });
    let sm_util_mean_pct = mean(accum.sm_util_sum_pct, accum.readings);

    EfficiencySample {
        duration_s,
        readings: accum.readings,
        gpu_energy_j,
        cpu_energy_j,
        total_energy_j,
        avg_power_w,
        sampled_mean_power_w: mean(accum.power_sum_mw, accum.readings)
            .map(|milliwatts| milliwatts / 1000.0),
        peak_power_w: accum.peak_power_w(),
        sm_util_mean_pct,
        sm_util_max_pct: if accum.readings == 0 {
            None
        } else {
            Some(f64::from(accum.sm_util_max_pct))
        },
        mem_util_mean_pct: mean(accum.mem_util_sum_pct, accum.readings),
        mem_util_max_pct: if accum.readings == 0 {
            None
        } else {
            Some(f64::from(accum.mem_util_max_pct))
        },
        sm_clock_mean_mhz: mean(accum.sm_clock_sum_mhz, accum.readings),
        mem_clock_mean_mhz: mean(accum.mem_clock_sum_mhz, accum.readings),
        pstate_mode: pstate_mode(&accum.pstate_histogram),
        pstate_histogram: accum.pstate_histogram,
        throttle_reasons: accum.throttle_reasons,
        vram_start_bytes: window.start.reading.vram_used_bytes,
        vram_end_bytes: window.end.reading.vram_used_bytes,
        vram_peak_bytes: accum.vram_peak_bytes,
        tokens: facts.tokens,
        engine_bytes: facts.engine_bytes,
        gpu_j_per_token: per(gpu_energy_j, facts.tokens),
        cpu_j_per_token: cpu_energy_j.and_then(|joules| per(joules, facts.tokens)),
        total_j_per_token: total_energy_j.and_then(|joules| per(joules, facts.tokens)),
        bytes_per_token: facts
            .engine_bytes
            .and_then(|bytes| per(bytes as f64, facts.tokens)),
        achieved_bytes_per_second,
        pct_of_hbm_roofline: achieved_bytes_per_second
            .map(|rate| rate / HBM_ROOFLINE_BYTES_PER_SECOND * 100.0),
        pct_of_pcie_link: achieved_bytes_per_second
            .map(|rate| rate / PCIE_LINK_BYTES_PER_SECOND * 100.0),
        gpu_busy_seconds: sm_util_mean_pct.map(|percent| percent / 100.0 * duration_s),
    }
}

/// The run-level energy bookkeeping: how much of the GPU's cumulative counter
/// the measured windows account for, and whether J/token × tokens reproduces the
/// counter deltas.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnergyAudit {
    /// The cumulative counter at the run bracket's start, joules.
    pub counter_start_j: f64,
    /// The cumulative counter at the run bracket's end, joules.
    pub counter_end_j: f64,
    /// Energy integrated over the measured sample windows, joules.
    pub sampled_j: f64,
    /// The cumulative counter's delta across the whole run bracket, joules.
    pub run_counter_j: f64,
    /// `run_counter_j - sampled_j`: energy spent outside the timed windows
    /// (resets, setup, an untimed prefill between decode samples, and the
    /// panel's own bracket reads between windows).
    pub gap_j: f64,
    /// `gap_j / run_counter_j`.
    pub gap_fraction: f64,
    /// [`RUN_GAP_TOLERANCE`].
    pub gap_tolerance: f64,
    /// Whether the timed windows account for the run's energy within
    /// [`RUN_GAP_TOLERANCE`]. A decode run that prefills between samples, or a
    /// run of very short windows whose brackets are a large share, is expected
    /// to fail this and to say so.
    pub run_covered: bool,
    /// `Σ gpu_j_per_token × tokens`: the panel's own arithmetic, recomputed
    /// from the reported per-token column.
    pub token_sum_j: f64,
    /// `token_sum_j - sampled_j`; zero up to floating-point rounding when every
    /// window reported its tokens.
    pub token_sum_residual_j: f64,
    /// The whole-run quantisation bound: one counter tick per window.
    pub resolution_j: f64,
    /// Whether the J/token round trip agrees with the counter deltas within the
    /// counter's resolution.
    pub arithmetic_consistent: bool,
}

/// The panel summary: one median/p10/p90 per field, over the run's windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EfficiencySummary {
    /// The device the panel watched.
    pub device_index: u32,
    /// The device's name, empty when NVML could not be opened.
    pub device_name: String,
    /// Why there is no panel, when there is none.
    pub unavailable: Option<String>,
    /// Measured windows that produced a panel.
    pub windows: usize,
    /// Cheap reads the 10 Hz thread completed.
    pub reads: u64,
    /// Mean cost of one 10 Hz read, microseconds.
    pub periodic_read_us_mean: f64,
    /// Worst 10 Hz read, microseconds.
    pub periodic_read_us_max: f64,
    /// Mean cost of one window bracket (the cheap set plus the cumulative
    /// counter read), microseconds.
    pub bracket_read_us_mean: f64,
    /// Worst window bracket, microseconds.
    pub bracket_read_us_max: f64,
    /// Reads or windows that failed. A failed window carries no panel.
    pub panel_errors: u64,
    /// The last failure.
    pub last_error: Option<String>,
    /// Why the CPU package counter was unavailable, if it was.
    pub cpu_energy_unavailable: Option<String>,
    /// Fields that could not be summarised, each with its reason.
    pub unavailable_fields: Vec<String>,
    /// Timed duration, seconds.
    pub duration_s: Option<Spread>,
    /// GPU energy, joules.
    pub gpu_energy_j: Option<Spread>,
    /// CPU energy, joules.
    pub cpu_energy_j: Option<Spread>,
    /// GPU + CPU energy, joules.
    pub total_energy_j: Option<Spread>,
    /// Average GPU power, watts (energy over the timed duration).
    pub avg_power_w: Option<Spread>,
    /// Mean of the 10 Hz power readings, watts.
    pub sampled_mean_power_w: Option<Spread>,
    /// Peak GPU power, watts.
    pub peak_power_w: Option<Spread>,
    /// Mean SM utilisation, percent.
    pub sm_util_mean_pct: Option<Spread>,
    /// Max SM utilisation, percent.
    pub sm_util_max_pct: Option<Spread>,
    /// Mean memory-controller utilisation, percent.
    pub mem_util_mean_pct: Option<Spread>,
    /// Max memory-controller utilisation, percent.
    pub mem_util_max_pct: Option<Spread>,
    /// Mean SM clock, MHz.
    pub sm_clock_mean_mhz: Option<Spread>,
    /// Mean memory clock, MHz.
    pub mem_clock_mean_mhz: Option<Spread>,
    /// GPU joules per token.
    pub gpu_j_per_token: Option<Spread>,
    /// CPU joules per token.
    pub cpu_j_per_token: Option<Spread>,
    /// Total joules per token.
    pub total_j_per_token: Option<Spread>,
    /// Engine bytes per token.
    pub bytes_per_token: Option<Spread>,
    /// Achieved engine bytes per second.
    pub achieved_bytes_per_second: Option<Spread>,
    /// Achieved bytes/s as a percentage of the 427 GB/s roofline.
    pub pct_of_hbm_roofline: Option<Spread>,
    /// Achieved bytes/s as a percentage of the 6.73 GiB/s link.
    pub pct_of_pcie_link: Option<Spread>,
    /// SM utilisation × time, seconds.
    pub gpu_busy_seconds: Option<Spread>,
    /// Start-of-window device memory, bytes.
    pub vram_start_bytes: Option<Spread>,
    /// End-of-window device memory, bytes.
    pub vram_end_bytes: Option<Spread>,
    /// Peak device memory over the windows, bytes, as a median of per-window
    /// peaks. The watchdog's `peak_vram_bytes` remains the run-wide maximum.
    pub vram_peak_bytes: Option<Spread>,
    /// The most frequent pstate over every window's readings.
    pub pstate_mode: Option<u32>,
    /// Readings per pstate over every window.
    pub pstate_histogram: [u32; PSTATE_STATES],
    /// Union of the throttle-reason bits observed.
    pub throttle_reasons: u64,
    /// The names of [`Self::throttle_reasons`]'s bits.
    pub throttle_names: Vec<String>,
    /// The run-level energy bookkeeping.
    pub energy_audit: Option<EnergyAudit>,
}

/// Collects one field's per-window values into a spread, or names why not.
fn spread_field(
    samples: &[EfficiencySample],
    name: &str,
    notes: &mut Vec<String>,
    value: fn(&EfficiencySample) -> Option<f64>,
) -> Option<Spread> {
    if samples.is_empty() {
        // The caller already noted that the run produced no window; one note for
        // that is a reason, one note per field is noise.
        return None;
    }
    let values: Vec<f64> = samples
        .iter()
        .filter_map(value)
        .filter(|value| value.is_finite())
        .collect();
    if values.len() < MIN_SAMPLES {
        notes.push(format!(
            "{name}: {} finite value(s), a median needs {MIN_SAMPLES}",
            values.len()
        ));
        return None;
    }
    match spread(&values) {
        Ok(report) => Some(report),
        Err(error) => {
            notes.push(format!("{name}: {error}"));
            None
        }
    }
}

/// The decoded names of the throttle-reason bits NVML documents.
fn throttle_names(mask: u64) -> Vec<String> {
    const BITS: [(u64, &str); 9] = [
        (0x1, "gpu_idle"),
        (0x2, "applications_clocks"),
        (0x4, "sw_power_cap"),
        (0x8, "hw_slowdown"),
        (0x10, "sync_boost"),
        (0x20, "sw_thermal"),
        (0x40, "hw_thermal"),
        (0x80, "hw_power_brake"),
        (0x100, "display_clock"),
    ];
    BITS.iter()
        .filter(|(bit, _)| mask & bit != 0)
        .map(|(_, name)| (*name).to_owned())
        .collect()
}

impl EfficiencySummary {
    fn build(state: &MeterState, cpu_energy_unavailable: Option<String>) -> EfficiencySummary {
        let samples = &state.windows;
        let mut unavailable_fields = Vec::new();
        if samples.is_empty() && state.unavailable.is_none() {
            unavailable_fields.push("no window produced a panel".to_owned());
        }

        let mut pstate_histogram = [0u32; PSTATE_STATES];
        let mut throttle_reasons = 0u64;
        for sample in samples {
            for (state, count) in sample.pstate_histogram.iter().enumerate() {
                pstate_histogram[state] = pstate_histogram[state].saturating_add(*count);
            }
            throttle_reasons |= sample.throttle_reasons;
        }

        let periodic_read_us_mean = if state.reads == 0 {
            0.0
        } else {
            state.read_ns_sum as f64 / state.reads as f64 / 1000.0
        };
        let bracket_read_us_mean = if state.bracket_reads == 0 {
            0.0
        } else {
            state.bracket_ns_sum as f64 / state.bracket_reads as f64 / 1000.0
        };

        let sampled_j: f64 = samples.iter().map(|sample| sample.gpu_energy_j).sum();
        let token_sum_j: f64 = samples
            .iter()
            .map(|sample| match (sample.gpu_j_per_token, sample.tokens) {
                (Some(joules), tokens) => joules * tokens as f64,
                _ => 0.0,
            })
            .sum();
        let energy_audit = match (&state.run_start, &state.run_end) {
            (Some(start), Some(end)) => {
                let run_counter_j =
                    counter_delta(start.energy_mj, end.energy_mj, u64::MAX) as f64 / 1000.0;
                let gap_j = run_counter_j - sampled_j;
                let gap_fraction = if run_counter_j > 0.0 {
                    gap_j / run_counter_j
                } else {
                    0.0
                };
                let token_sum_residual_j = token_sum_j - sampled_j;
                let resolution_j = samples.len() as f64 * ENERGY_COUNTER_RESOLUTION_J;
                Some(EnergyAudit {
                    counter_start_j: start.energy_mj as f64 / 1000.0,
                    counter_end_j: end.energy_mj as f64 / 1000.0,
                    sampled_j,
                    run_counter_j,
                    gap_j,
                    gap_fraction,
                    gap_tolerance: RUN_GAP_TOLERANCE,
                    run_covered: run_counter_j > 0.0 && gap_fraction.abs() <= RUN_GAP_TOLERANCE,
                    token_sum_j,
                    token_sum_residual_j,
                    resolution_j,
                    arithmetic_consistent: token_sum_residual_j.abs() <= resolution_j,
                })
            }
            _ => {
                unavailable_fields.push("energy_audit: the run was not bracketed".to_owned());
                None
            }
        };

        EfficiencySummary {
            device_index: state.device_index,
            device_name: state.device_name.clone(),
            unavailable: state.unavailable.clone(),
            windows: samples.len(),
            reads: state.reads,
            periodic_read_us_mean,
            periodic_read_us_max: state.read_ns_max as f64 / 1000.0,
            bracket_read_us_mean,
            bracket_read_us_max: state.bracket_ns_max as f64 / 1000.0,
            panel_errors: state.panel_errors,
            last_error: state.last_error.clone(),
            cpu_energy_unavailable,
            duration_s: spread_field(samples, "duration_s", &mut unavailable_fields, |sample| {
                Some(sample.duration_s)
            }),
            gpu_energy_j: spread_field(
                samples,
                "gpu_energy_j",
                &mut unavailable_fields,
                |sample| Some(sample.gpu_energy_j),
            ),
            cpu_energy_j: spread_field(
                samples,
                "cpu_energy_j",
                &mut unavailable_fields,
                |sample| sample.cpu_energy_j,
            ),
            total_energy_j: spread_field(
                samples,
                "total_energy_j",
                &mut unavailable_fields,
                |sample| sample.total_energy_j,
            ),
            avg_power_w: spread_field(samples, "avg_power_w", &mut unavailable_fields, |sample| {
                Some(sample.avg_power_w)
            }),
            sampled_mean_power_w: spread_field(
                samples,
                "sampled_mean_power_w",
                &mut unavailable_fields,
                |sample| sample.sampled_mean_power_w,
            ),
            peak_power_w: spread_field(
                samples,
                "peak_power_w",
                &mut unavailable_fields,
                |sample| sample.peak_power_w,
            ),
            sm_util_mean_pct: spread_field(
                samples,
                "sm_util_mean_pct",
                &mut unavailable_fields,
                |sample| sample.sm_util_mean_pct,
            ),
            sm_util_max_pct: spread_field(
                samples,
                "sm_util_max_pct",
                &mut unavailable_fields,
                |sample| sample.sm_util_max_pct,
            ),
            mem_util_mean_pct: spread_field(
                samples,
                "mem_util_mean_pct",
                &mut unavailable_fields,
                |sample| sample.mem_util_mean_pct,
            ),
            mem_util_max_pct: spread_field(
                samples,
                "mem_util_max_pct",
                &mut unavailable_fields,
                |sample| sample.mem_util_max_pct,
            ),
            sm_clock_mean_mhz: spread_field(
                samples,
                "sm_clock_mean_mhz",
                &mut unavailable_fields,
                |sample| sample.sm_clock_mean_mhz,
            ),
            mem_clock_mean_mhz: spread_field(
                samples,
                "mem_clock_mean_mhz",
                &mut unavailable_fields,
                |sample| sample.mem_clock_mean_mhz,
            ),
            gpu_j_per_token: spread_field(
                samples,
                "gpu_j_per_token",
                &mut unavailable_fields,
                |sample| sample.gpu_j_per_token,
            ),
            cpu_j_per_token: spread_field(
                samples,
                "cpu_j_per_token",
                &mut unavailable_fields,
                |sample| sample.cpu_j_per_token,
            ),
            total_j_per_token: spread_field(
                samples,
                "total_j_per_token",
                &mut unavailable_fields,
                |sample| sample.total_j_per_token,
            ),
            bytes_per_token: spread_field(
                samples,
                "bytes_per_token",
                &mut unavailable_fields,
                |sample| sample.bytes_per_token,
            ),
            achieved_bytes_per_second: spread_field(
                samples,
                "achieved_bytes_per_second",
                &mut unavailable_fields,
                |sample| sample.achieved_bytes_per_second,
            ),
            pct_of_hbm_roofline: spread_field(
                samples,
                "pct_of_hbm_roofline",
                &mut unavailable_fields,
                |sample| sample.pct_of_hbm_roofline,
            ),
            pct_of_pcie_link: spread_field(
                samples,
                "pct_of_pcie_link",
                &mut unavailable_fields,
                |sample| sample.pct_of_pcie_link,
            ),
            gpu_busy_seconds: spread_field(
                samples,
                "gpu_busy_seconds",
                &mut unavailable_fields,
                |sample| sample.gpu_busy_seconds,
            ),
            vram_start_bytes: spread_field(
                samples,
                "vram_start_bytes",
                &mut unavailable_fields,
                |sample| Some(sample.vram_start_bytes as f64),
            ),
            vram_end_bytes: spread_field(
                samples,
                "vram_end_bytes",
                &mut unavailable_fields,
                |sample| Some(sample.vram_end_bytes as f64),
            ),
            vram_peak_bytes: spread_field(
                samples,
                "vram_peak_bytes",
                &mut unavailable_fields,
                |sample| Some(sample.vram_peak_bytes as f64),
            ),
            pstate_mode: pstate_mode(&pstate_histogram),
            pstate_histogram,
            throttle_reasons,
            throttle_names: throttle_names(throttle_reasons),
            energy_audit,
            unavailable_fields,
        }
    }
}

impl EfficiencySummary {
    /// Every numeric column of the panel, in the order the printed block lists
    /// them, each with the spread this run produced for it.
    ///
    /// One list names the columns, so the `n/a` line the block prints above its
    /// numbers cannot drift from the columns printed below it.
    fn columns(&self) -> [(&'static str, Option<&Spread>); 24] {
        [
            ("duration_s", self.duration_s.as_ref()),
            ("gpu_energy_j", self.gpu_energy_j.as_ref()),
            ("cpu_energy_j", self.cpu_energy_j.as_ref()),
            ("total_energy_j", self.total_energy_j.as_ref()),
            ("avg_power_w", self.avg_power_w.as_ref()),
            ("sampled_mean_power_w", self.sampled_mean_power_w.as_ref()),
            ("peak_power_w", self.peak_power_w.as_ref()),
            ("sm_util_mean_pct", self.sm_util_mean_pct.as_ref()),
            ("sm_util_max_pct", self.sm_util_max_pct.as_ref()),
            ("mem_util_mean_pct", self.mem_util_mean_pct.as_ref()),
            ("mem_util_max_pct", self.mem_util_max_pct.as_ref()),
            ("sm_clock_mean_mhz", self.sm_clock_mean_mhz.as_ref()),
            ("mem_clock_mean_mhz", self.mem_clock_mean_mhz.as_ref()),
            ("gpu_j_per_token", self.gpu_j_per_token.as_ref()),
            ("cpu_j_per_token", self.cpu_j_per_token.as_ref()),
            ("total_j_per_token", self.total_j_per_token.as_ref()),
            ("bytes_per_token", self.bytes_per_token.as_ref()),
            (
                "achieved_bytes_per_second",
                self.achieved_bytes_per_second.as_ref(),
            ),
            ("pct_of_hbm_roofline", self.pct_of_hbm_roofline.as_ref()),
            ("pct_of_pcie_link", self.pct_of_pcie_link.as_ref()),
            ("gpu_busy_seconds", self.gpu_busy_seconds.as_ref()),
            ("vram_start_bytes", self.vram_start_bytes.as_ref()),
            ("vram_end_bytes", self.vram_end_bytes.as_ref()),
            ("vram_peak_bytes", self.vram_peak_bytes.as_ref()),
        ]
    }

    /// The columns this run could not report, in block order - the one-line
    /// `n/a` note the printed block puts above its numbers so a partial panel is
    /// not read as an all-zero one. Empty when every column reported.
    ///
    /// This is a report, not a verdict: a column missing here has never made a
    /// run fail, and never may (see the module docs).
    pub fn unavailable_columns(&self) -> Vec<&'static str> {
        self.columns()
            .iter()
            .filter(|(_, spread)| spread.is_none())
            .map(|(name, _)| *name)
            .collect()
    }
}

/// The sampler's mutable state, shared between the 10 Hz thread and the
/// window brackets.
struct MeterState {
    /// The bracket handle. The 10 Hz thread owns its own source, so no read
    /// this handle makes can wait behind a periodic read.
    bracket_source: Option<Box<dyn EfficiencySource>>,
    device_index: u32,
    device_name: String,
    unavailable: Option<String>,
    history: VecDeque<EfficiencyReading>,
    windows: Vec<EfficiencySample>,
    reads: u64,
    read_ns_sum: u128,
    read_ns_max: u64,
    bracket_reads: u64,
    bracket_ns_sum: u128,
    bracket_ns_max: u64,
    panel_errors: u64,
    last_error: Option<String>,
    run_start: Option<Bracket>,
    run_end: Option<Bracket>,
}

impl MeterState {
    fn new(
        bracket_source: Option<Box<dyn EfficiencySource>>,
        device_index: u32,
        device_name: String,
        unavailable: Option<String>,
    ) -> MeterState {
        let mut history = VecDeque::new();
        history.reserve_exact(HISTORY);
        MeterState {
            bracket_source,
            device_index,
            device_name,
            unavailable,
            history,
            windows: Vec::with_capacity(16),
            reads: 0,
            read_ns_sum: 0,
            read_ns_max: 0,
            bracket_reads: 0,
            bracket_ns_sum: 0,
            bracket_ns_max: 0,
            panel_errors: 0,
            last_error: None,
            run_start: None,
            run_end: None,
        }
    }

    /// Records one cheap read the sampler thread made outside the lock. The
    /// read's cost was measured around the source call, not around the
    /// bookkeeping.
    fn record_read(&mut self, result: Result<EfficiencyReading, String>, elapsed_ns: u128) {
        self.reads = self.reads.saturating_add(1);
        self.read_ns_sum = self.read_ns_sum.saturating_add(elapsed_ns);
        self.read_ns_max = self
            .read_ns_max
            .max(u64::try_from(elapsed_ns).unwrap_or(u64::MAX));
        match result {
            Ok(reading) => self.push_history(reading),
            Err(error) => self.record_error(error),
        }
    }

    /// Appends to the fixed history, dropping the oldest reading once full. No
    /// allocation after construction.
    fn push_history(&mut self, reading: EfficiencyReading) {
        if self.history.len() == HISTORY {
            self.history.pop_front();
        }
        self.history.push_back(reading);
    }

    fn record_error(&mut self, error: String) {
        self.panel_errors = self.panel_errors.saturating_add(1);
        self.last_error = Some(error);
    }

    /// Reads the cumulative counter and the cheap set once, for a bracket.
    ///
    /// The counter is read **first**: it is the field the window's energy is
    /// built from, and a cheap read that blocks (utilisation queries can) must
    /// not move the energy past the window's end.
    fn bracket(&mut self) -> Option<Bracket> {
        let source = self.bracket_source.as_mut()?;
        let started = Instant::now();
        let energy = source.energy_mj();
        let reading = source.read();
        let elapsed_ns = started.elapsed().as_nanos();
        self.bracket_reads = self.bracket_reads.saturating_add(1);
        self.bracket_ns_sum = self.bracket_ns_sum.saturating_add(elapsed_ns);
        self.bracket_ns_max = self
            .bracket_ns_max
            .max(u64::try_from(elapsed_ns).unwrap_or(u64::MAX));
        match (reading, energy) {
            (Ok(reading), Ok(energy_mj)) => Some(Bracket { energy_mj, reading }),
            (Err(error), _) | (_, Err(error)) => {
                self.record_error(error);
                None
            }
        }
    }

    fn begin_window(&mut self) -> WindowStart {
        let at = Instant::now();
        WindowStart {
            at,
            bracket: self.bracket(),
        }
    }

    fn end_window(&mut self, start: WindowStart, elapsed: Duration, facts: SampleFacts) {
        let Some(bracket_start) = start.bracket else {
            // The begin already recorded why; nothing to integrate.
            return;
        };
        let at = Instant::now();
        let Some(bracket_end) = self.bracket() else {
            return;
        };
        if self.run_start.is_none() {
            self.run_start = Some(bracket_start);
        }
        self.run_end = Some(bracket_end);
        let window = Window {
            start_at: start.at,
            start: bracket_start,
            end_at: at,
            end: bracket_end,
            elapsed_s: elapsed.as_secs_f64(),
        };
        let sample = integrate(&window, &self.history, facts);
        self.windows.push(sample);
    }
}

/// The real sampler: a 10 Hz thread over one [`EfficiencySource`], plus the
/// window brackets the measured samples take themselves.
///
/// The thread reads only the cheap counters ([`EfficiencySource::read`]), so a
/// 30 ms decode sample is not competing with a 2.3 ms energy query. The
/// cumulative energy read happens exactly twice per window, outside the timed
/// region, and its cost is reported with the rest.
pub struct EfficiencySampler {
    shared: Arc<Mutex<MeterState>>,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl EfficiencySampler {
    /// Starts a sampler over `source`. The thread runs until the sampler is
    /// dropped.
    pub fn start(mut source: Box<dyn EfficiencySource>, interval: Duration) -> EfficiencySampler {
        let device_index = source.device_index();
        let device_name = source.device_name().to_owned();
        let bracket_source = match source.duplicate() {
            Ok(bracket) => bracket,
            Err(error) => {
                return EfficiencySampler::unavailable(
                    device_index,
                    format!("cannot open the bracket handle: {error}"),
                );
            }
        };
        let shared = Arc::new(Mutex::new(MeterState::new(
            Some(bracket_source),
            device_index,
            device_name,
            None,
        )));
        let stop = Arc::new(AtomicBool::new(false));
        let thread_shared = Arc::clone(&shared);
        let thread_stop = Arc::clone(&stop);
        let spawned = thread::Builder::new()
            .name("inferno-perf-sampler".to_owned())
            .spawn(move || sampler_loop(source, thread_shared, thread_stop, interval));
        match spawned {
            Ok(handle) => EfficiencySampler {
                shared,
                stop,
                thread: Mutex::new(Some(handle)),
            },
            Err(error) => {
                let mut state = lock(&shared);
                state.bracket_source = None;
                state.unavailable = Some(format!("cannot spawn the sampler thread: {error}"));
                drop(state);
                EfficiencySampler {
                    shared,
                    stop,
                    thread: Mutex::new(None),
                }
            }
        }
    }

    /// A sampler that reports why it has no panel and otherwise does nothing.
    pub fn unavailable(device_index: u32, reason: String) -> EfficiencySampler {
        EfficiencySampler {
            shared: Arc::new(Mutex::new(MeterState::new(
                None,
                device_index,
                String::new(),
                Some(reason),
            ))),
            stop: Arc::new(AtomicBool::new(false)),
            thread: Mutex::new(None),
        }
    }
}

impl SampleMeter for EfficiencySampler {
    fn begin(&self) -> WindowStart {
        lock(&self.shared).begin_window()
    }

    fn end(&self, start: WindowStart, elapsed: Duration, facts: SampleFacts) {
        lock(&self.shared).end_window(start, elapsed, facts);
    }

    fn summary(&self) -> Option<EfficiencySummary> {
        let state = lock(&self.shared);
        let cpu_energy_unavailable = state
            .bracket_source
            .as_ref()
            .and_then(|source| source.cpu_energy_unavailable());
        Some(EfficiencySummary::build(&state, cpu_energy_unavailable))
    }
}

impl Drop for EfficiencySampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Ok(mut slot) = self.thread.lock()
            && let Some(handle) = slot.take()
        {
            let _ = handle.join();
        }
    }
}

/// Locks a meter mutex, recovering from a poisoned one: a panic on the sampler
/// thread must not turn a measurement into a second panic.
fn lock(shared: &Arc<Mutex<MeterState>>) -> MutexGuard<'_, MeterState> {
    shared.lock().unwrap_or_else(|poison| poison.into_inner())
}

/// The 10 Hz loop. It owns its source and reads **outside** the state lock, so
/// a blocking management query delays only the next reading — never a window
/// bracket. It exits within one short sleep of `stop` being set.
fn sampler_loop(
    mut source: Box<dyn EfficiencySource>,
    shared: Arc<Mutex<MeterState>>,
    stop: Arc<AtomicBool>,
    interval: Duration,
) {
    let interval = interval.max(MIN_SAMPLE_INTERVAL);
    loop {
        let started = Instant::now();
        let result = source.read();
        let elapsed_ns = started.elapsed().as_nanos();
        {
            let mut state = lock(&shared);
            state.record_read(result, elapsed_ns);
        }
        if !sleep_interruptible(&stop, interval) {
            break;
        }
    }
}

/// Sleeps for `duration`, waking to check `stop`. Returns false when stopped.
fn sleep_interruptible(stop: &AtomicBool, duration: Duration) -> bool {
    let deadline = Instant::now() + duration;
    while !stop.load(Ordering::Acquire) {
        let now = Instant::now();
        if now >= deadline {
            return true;
        }
        thread::sleep((deadline - now).min(Duration::from_millis(20)));
    }
    false
}

/// The CPU package energy counter, from `/sys/class/powercap/intel-rapl:0/`.
///
/// The counter is read into a fixed buffer with a seek back to the start, so a
/// read allocates nothing. The wrap point is read once at open: this box's
/// counter wraps every 65.5 kJ, about 15 minutes at 70 W.
struct CpuEnergy {
    file: File,
    wrap_uj: u64,
    path: PathBuf,
}

impl CpuEnergy {
    fn open(path: &Path) -> Result<CpuEnergy, String> {
        let wrap_path = path.with_file_name("max_energy_range_uj");
        let wrap_text = std::fs::read_to_string(&wrap_path)
            .map_err(|error| format!("cannot read {}: {error}", wrap_path.display()))?;
        let wrap_uj = parse_counter(&wrap_text).map_err(|error| {
            format!(
                "{} is not a counter wrap point: {error}",
                wrap_path.display()
            )
        })?;
        let file = OpenOptions::new()
            .read(true)
            .open(path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        Ok(CpuEnergy {
            file,
            wrap_uj,
            path: path.to_path_buf(),
        })
    }

    fn read_uj(&mut self) -> Result<u64, String> {
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|error| format!("cannot seek {}: {error}", self.path.display()))?;
        let mut buffer = [0u8; 32];
        let read = self
            .file
            .read(&mut buffer)
            .map_err(|error| format!("cannot read {}: {error}", self.path.display()))?;
        let text = std::str::from_utf8(&buffer[..read])
            .map_err(|error| format!("{} is not UTF-8: {error}", self.path.display()))?;
        parse_counter(text)
            .map_err(|error| format!("{} is not a counter: {error}", self.path.display()))
    }
}

/// Parses a sysfs counter: decimal digits and one trailing newline.
fn parse_counter(text: &str) -> Result<u64, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("empty".to_owned());
    }
    trimmed
        .parse()
        .map_err(|error| format!("not a number ({trimmed}): {error}"))
}

type NvmlResult = std::ffi::c_int;

type NvmlInit = unsafe extern "C" fn() -> NvmlResult;
type NvmlShutdown = unsafe extern "C" fn() -> NvmlResult;
type NvmlDeviceGetCount = unsafe extern "C" fn(*mut std::ffi::c_uint) -> NvmlResult;
type NvmlDeviceGetHandleByIndex =
    unsafe extern "C" fn(std::ffi::c_uint, *mut *mut c_void) -> NvmlResult;
type NvmlDeviceGetName =
    unsafe extern "C" fn(*mut c_void, *mut std::ffi::c_char, std::ffi::c_uint) -> NvmlResult;
type NvmlDeviceGetTotalEnergyConsumption =
    unsafe extern "C" fn(*mut c_void, *mut std::ffi::c_ulonglong) -> NvmlResult;
type NvmlDeviceGetPowerUsage =
    unsafe extern "C" fn(*mut c_void, *mut std::ffi::c_uint) -> NvmlResult;
type NvmlDeviceGetUtilizationRates =
    unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> NvmlResult;
type NvmlDeviceGetClockInfo =
    unsafe extern "C" fn(*mut c_void, std::ffi::c_uint, *mut std::ffi::c_uint) -> NvmlResult;
type NvmlDeviceGetPerformanceState =
    unsafe extern "C" fn(*mut c_void, *mut std::ffi::c_uint) -> NvmlResult;
type NvmlDeviceGetCurrentClocksThrottleReasons =
    unsafe extern "C" fn(*mut c_void, *mut std::ffi::c_ulonglong) -> NvmlResult;
type NvmlDeviceGetMemoryInfo = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> NvmlResult;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NvmlUtilization {
    gpu: std::ffi::c_uint,
    memory: std::ffi::c_uint,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NvmlMemory {
    total: std::ffi::c_ulonglong,
    free: std::ffi::c_ulonglong,
    used: std::ffi::c_ulonglong,
}

/// NVML's clock domains.
const NVML_CLOCK_SM: std::ffi::c_uint = 1;
const NVML_CLOCK_MEM: std::ffi::c_uint = 2;

/// `NVML_DEVICE_NAME_V2_BUFFER_SIZE`.
const NVML_NAME_BYTES: usize = 96;

/// One loaded NVML with the symbols this module uses.
struct NvmlLibrary {
    handle: *mut c_void,
    init: NvmlInit,
    shutdown: NvmlShutdown,
    get_count: NvmlDeviceGetCount,
    get_handle: NvmlDeviceGetHandleByIndex,
    get_name: NvmlDeviceGetName,
    get_energy: NvmlDeviceGetTotalEnergyConsumption,
    get_power: NvmlDeviceGetPowerUsage,
    get_utilization: NvmlDeviceGetUtilizationRates,
    get_clock: NvmlDeviceGetClockInfo,
    get_pstate: NvmlDeviceGetPerformanceState,
    get_throttle: NvmlDeviceGetCurrentClocksThrottleReasons,
    get_memory: NvmlDeviceGetMemoryInfo,
}

impl NvmlLibrary {
    fn load() -> Result<NvmlLibrary, String> {
        // SAFETY: `dlopen` with a NUL-terminated name and `RTLD_NOW`; the
        // handle is owned by this struct and closed in `Drop`.
        let handle = unsafe { libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW) };
        if handle.is_null() {
            return Err(format!(
                "cannot load libnvidia-ml.so.1: {}",
                dlerror_message()
            ));
        }
        // SAFETY: every `symbol` call below is told the exact C signature of
        // the name it resolves; on a failure the handle is closed here.
        let resolved = unsafe {
            (|| -> Result<NvmlLibrary, String> {
                Ok(NvmlLibrary {
                    handle,
                    init: symbol(handle, c"nvmlInit_v2", c"nvmlInit")?,
                    shutdown: symbol(handle, c"nvmlShutdown", c"nvmlShutdown")?,
                    get_count: symbol(handle, c"nvmlDeviceGetCount_v2", c"nvmlDeviceGetCount")?,
                    get_handle: symbol(
                        handle,
                        c"nvmlDeviceGetHandleByIndex_v2",
                        c"nvmlDeviceGetHandleByIndex",
                    )?,
                    get_name: symbol(handle, c"nvmlDeviceGetName", c"nvmlDeviceGetName")?,
                    get_energy: symbol(
                        handle,
                        c"nvmlDeviceGetTotalEnergyConsumption",
                        c"nvmlDeviceGetTotalEnergyConsumption",
                    )?,
                    get_power: symbol(
                        handle,
                        c"nvmlDeviceGetPowerUsage",
                        c"nvmlDeviceGetPowerUsage",
                    )?,
                    get_utilization: symbol(
                        handle,
                        c"nvmlDeviceGetUtilizationRates",
                        c"nvmlDeviceGetUtilizationRates",
                    )?,
                    get_clock: symbol(
                        handle,
                        c"nvmlDeviceGetClockInfo",
                        c"nvmlDeviceGetClockInfo",
                    )?,
                    get_pstate: symbol(
                        handle,
                        c"nvmlDeviceGetPerformanceState",
                        c"nvmlDeviceGetPerformanceState",
                    )?,
                    get_throttle: symbol(
                        handle,
                        c"nvmlDeviceGetCurrentClocksThrottleReasons",
                        c"nvmlDeviceGetCurrentClocksThrottleReasons",
                    )?,
                    get_memory: symbol(
                        handle,
                        c"nvmlDeviceGetMemoryInfo",
                        c"nvmlDeviceGetMemoryInfo",
                    )?,
                })
            })()
        };
        match resolved {
            Ok(library) => Ok(library),
            Err(error) => {
                // SAFETY: the handle came from `dlopen` above and no library
                // value owns it on this path.
                unsafe {
                    let _ = libc::dlclose(handle);
                }
                Err(error)
            }
        }
    }
}

impl Drop for NvmlLibrary {
    fn drop(&mut self) {
        // SAFETY: this struct owns the init/shutdown pairing and the handle.
        unsafe {
            let _ = (self.shutdown)();
            let _ = libc::dlclose(self.handle);
        }
    }
}

/// The message `dlerror` has for the last failure, consumed as `dlerror`
/// intends.
fn dlerror_message() -> String {
    // SAFETY: `dlerror` returns either null or a NUL-terminated string valid
    // until the next `dlerror`/`dlopen` call on this thread.
    let pointer = unsafe { libc::dlerror() };
    if pointer.is_null() {
        return "no detail from dlerror".to_owned();
    }
    // SAFETY: as above; the string is NUL-terminated.
    unsafe { std::ffi::CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

/// Resolves `primary`, falling back to `legacy` when the versioned name is not
/// exported.
///
/// # Safety
///
/// `handle` must be an open `dlopen` handle and `T` must be the exact C
/// signature of the symbol.
unsafe fn symbol<T: Copy>(
    handle: *mut c_void,
    primary: &std::ffi::CStr,
    legacy: &std::ffi::CStr,
) -> Result<T, String> {
    for name in [primary, legacy] {
        // SAFETY: the caller guarantees the handle and the type; `dlsym`
        // returns null when the name is not exported.
        let pointer = unsafe { libc::dlsym(handle, name.as_ptr()) };
        if !pointer.is_null() {
            // SAFETY: a non-null `dlsym` result for a function symbol has the
            // declared signature; the caller is responsible for `T`.
            return Ok(unsafe { std::mem::transmute_copy(&pointer) });
        }
    }
    Err(format!(
        "libnvidia-ml.so.1 does not export {}",
        primary.to_string_lossy()
    ))
}

/// The real source: one NVML device plus the CPU package counter.
///
/// Loading the library and probing the energy counter happen once, before the
/// sampler starts, so a driver without the counter is a named unavailability
/// rather than a run of failed windows.
pub struct NvmlSource {
    library: NvmlLibrary,
    device: *mut c_void,
    index: u32,
    name: String,
    cpu: Option<CpuEnergy>,
    cpu_error: Option<String>,
}

// SAFETY: every NVML entry point this struct holds is documented as safe to
// call from any thread, and the struct is only ever used behind the sampler's
// mutex, which serialises every call anyway. The raw `device` handle is a
// process-wide identifier, not a thread-affine context.
unsafe impl Send for NvmlSource {}

impl NvmlSource {
    /// The path I-067 names for the CPU package counter.
    pub const RAPL_PATH: &'static str = "/sys/class/powercap/intel-rapl:0/energy_uj";

    /// Opens `index` through `libnvidia-ml.so.1` and the package counter at
    /// [`Self::RAPL_PATH`]. A missing CPU counter does not fail the open.
    pub fn open(index: u32) -> Result<NvmlSource, String> {
        let library = NvmlLibrary::load()?;
        // SAFETY: the library is loaded and `init` is its own entry point.
        let code = unsafe { (library.init)() };
        if code != 0 {
            return Err(format!("nvmlInit_v2 failed: {code}"));
        }
        // SAFETY: the call takes a writable count.
        let mut count: std::ffi::c_uint = 0;
        let code = unsafe { (library.get_count)(&mut count) };
        if code != 0 {
            return Err(format!("nvmlDeviceGetCount_v2 failed: {code}"));
        }
        if index >= count {
            return Err(format!(
                "device {index} does not exist; NVML reports {count} device(s)"
            ));
        }
        // SAFETY: the call takes an index below the count and a writable handle.
        let mut device: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (library.get_handle)(index, &mut device) };
        if code != 0 || device.is_null() {
            return Err(format!(
                "nvmlDeviceGetHandleByIndex_v2({index}) failed: {code}"
            ));
        }
        let mut name_buffer = [0i8; NVML_NAME_BYTES];
        // SAFETY: the buffer holds `NVML_NAME_BYTES` bytes, which is the size
        // NVML documents for a device name.
        let code = unsafe {
            (library.get_name)(
                device,
                name_buffer.as_mut_ptr(),
                NVML_NAME_BYTES as std::ffi::c_uint,
            )
        };
        if code != 0 {
            return Err(format!("nvmlDeviceGetName({index}) failed: {code}"));
        }
        // SAFETY: NVML wrote a NUL-terminated name into the buffer.
        let name = unsafe { std::ffi::CStr::from_ptr(name_buffer.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        // Probe the cumulative counter now: a driver that rejects it cannot
        // produce a panel, and the caller should hear that once, not per window.
        // SAFETY: the device handle is live and the out-parameter is writable.
        let mut probe: std::ffi::c_ulonglong = 0;
        let code = unsafe { (library.get_energy)(device, &mut probe) };
        if code != 0 {
            return Err(format!(
                "nvmlDeviceGetTotalEnergyConsumption({index}) failed: {code}"
            ));
        }
        let (cpu, cpu_error) = match CpuEnergy::open(Path::new(Self::RAPL_PATH)) {
            Ok(counter) => (Some(counter), None),
            Err(reason) => (None, Some(reason)),
        };
        Ok(NvmlSource {
            library,
            device,
            index,
            name,
            cpu,
            cpu_error,
        })
    }

    /// The device handle, for the reads.
    fn handle(&self) -> *mut c_void {
        self.device
    }
}

impl EfficiencySource for NvmlSource {
    fn device_index(&self) -> u32 {
        self.index
    }

    fn device_name(&self) -> &str {
        &self.name
    }

    fn read(&mut self) -> Result<EfficiencyReading, String> {
        let handle = self.handle();
        let mut power: std::ffi::c_uint = 0;
        // SAFETY: the handle is live and the out-parameter is writable.
        let code = unsafe { (self.library.get_power)(handle, &mut power) };
        if code != 0 {
            return Err(format!("nvmlDeviceGetPowerUsage failed: {code}"));
        }
        let mut utilization = NvmlUtilization::default();
        // SAFETY: as above.
        let code = unsafe { (self.library.get_utilization)(handle, &mut utilization) };
        if code != 0 {
            return Err(format!("nvmlDeviceGetUtilizationRates failed: {code}"));
        }
        let mut sm_clock: std::ffi::c_uint = 0;
        // SAFETY: as above; `NVML_CLOCK_SM` is a documented domain.
        let code = unsafe { (self.library.get_clock)(handle, NVML_CLOCK_SM, &mut sm_clock) };
        if code != 0 {
            return Err(format!("nvmlDeviceGetClockInfo(SM) failed: {code}"));
        }
        let mut mem_clock: std::ffi::c_uint = 0;
        // SAFETY: as above; `NVML_CLOCK_MEM` is a documented domain.
        let code = unsafe { (self.library.get_clock)(handle, NVML_CLOCK_MEM, &mut mem_clock) };
        if code != 0 {
            return Err(format!("nvmlDeviceGetClockInfo(MEM) failed: {code}"));
        }
        let mut pstate: std::ffi::c_uint = 0;
        // SAFETY: as above.
        let code = unsafe { (self.library.get_pstate)(handle, &mut pstate) };
        if code != 0 {
            return Err(format!("nvmlDeviceGetPerformanceState failed: {code}"));
        }
        let mut throttle: std::ffi::c_ulonglong = 0;
        // SAFETY: as above.
        let code = unsafe { (self.library.get_throttle)(handle, &mut throttle) };
        if code != 0 {
            return Err(format!(
                "nvmlDeviceGetCurrentClocksThrottleReasons failed: {code}"
            ));
        }
        let mut memory = NvmlMemory::default();
        // SAFETY: as above.
        let code = unsafe { (self.library.get_memory)(handle, &mut memory) };
        if code != 0 {
            return Err(format!("nvmlDeviceGetMemoryInfo failed: {code}"));
        }
        let cpu_energy_uj = match self.cpu.as_mut() {
            Some(counter) => match counter.read_uj() {
                Ok(reading) => Some(reading),
                Err(error) => {
                    if self.cpu_error.is_none() {
                        self.cpu_error = Some(error);
                    }
                    None
                }
            },
            None => None,
        };
        Ok(EfficiencyReading {
            at: Instant::now(),
            power_mw: power,
            sm_util_pct: utilization.gpu,
            mem_util_pct: utilization.memory,
            sm_clock_mhz: sm_clock,
            mem_clock_mhz: mem_clock,
            pstate,
            throttle_reasons: throttle,
            vram_used_bytes: memory.used,
            cpu_energy_uj,
            cpu_wrap_uj: self.cpu.as_ref().map(|counter| counter.wrap_uj),
        })
    }

    fn energy_mj(&mut self) -> Result<u64, String> {
        let mut energy: std::ffi::c_ulonglong = 0;
        // SAFETY: the device handle is live and the out-parameter is writable.
        let code = unsafe { (self.library.get_energy)(self.handle(), &mut energy) };
        if code != 0 {
            return Err(format!(
                "nvmlDeviceGetTotalEnergyConsumption failed: {code}"
            ));
        }
        Ok(energy)
    }

    fn cpu_energy_unavailable(&self) -> Option<String> {
        self.cpu_error.clone()
    }

    fn duplicate(&mut self) -> Result<Box<dyn EfficiencySource>, String> {
        Ok(Box::new(NvmlSource::open(self.index)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    /// A reading from the idle column the issue measured on this box, or the
    /// loaded one. The numbers are the ranges the acceptance test names:
    /// 3.3 W / 0 % / 495 MHz idle, 70 W / 99 % / 3007 MHz loaded.
    fn reading(at: Instant, loaded: bool, vram: u64) -> EfficiencyReading {
        if loaded {
            EfficiencyReading {
                at,
                power_mw: 70_000,
                sm_util_pct: 99,
                mem_util_pct: 61,
                sm_clock_mhz: 3007,
                mem_clock_mhz: 15_501,
                pstate: 0,
                throttle_reasons: 0x4,
                vram_used_bytes: vram,
                cpu_energy_uj: Some(1_000_000),
                cpu_wrap_uj: Some(65_532_610_987),
            }
        } else {
            EfficiencyReading {
                at,
                power_mw: 3_320,
                sm_util_pct: 0,
                mem_util_pct: 0,
                sm_clock_mhz: 495,
                mem_clock_mhz: 405,
                pstate: 8,
                throttle_reasons: 0x1,
                vram_used_bytes: vram,
                cpu_energy_uj: Some(1_000_000),
                cpu_wrap_uj: Some(65_532_610_987),
            }
        }
    }

    fn bracket(reading: EfficiencyReading, energy_mj: u64) -> Bracket {
        Bracket { energy_mj, reading }
    }

    fn window(
        start: EfficiencyReading,
        end: EfficiencyReading,
        start_mj: u64,
        end_mj: u64,
        elapsed_s: f64,
    ) -> Window {
        Window {
            start_at: start.at,
            start: bracket(start, start_mj),
            end_at: end.at,
            end: bracket(end, end_mj),
            elapsed_s,
        }
    }

    #[test]
    fn a_counter_delta_wraps_once() {
        assert_eq!(500, counter_delta(1_000, 1_500, u64::MAX));
        assert_eq!(100, counter_delta(65_532_610_900, 13, 65_532_610_987));
        assert_eq!(0, counter_delta(7, 7, 100));
    }

    #[test]
    fn the_package_counter_parses_a_sysfs_value() {
        assert_eq!(
            65_532_610_987,
            parse_counter("65532610987\n").expect("digits")
        );
        assert!(parse_counter("").is_err());
        assert!(parse_counter("nope\n").is_err());
    }

    #[test]
    fn an_idle_and_a_loaded_window_differ_by_the_measured_ranges() {
        let start = Instant::now();
        let idle_end = start + Duration::from_secs(1);
        let idle = window(
            reading(start, false, 2 * 1024 * 1024),
            reading(idle_end, false, 2 * 1024 * 1024),
            5_000,
            8_000,
            1.0,
        );
        let loaded_end = start + Duration::from_secs(3);
        let loaded = window(
            reading(start, true, 15_000_000_000),
            reading(loaded_end, true, 15_100_000_000),
            6_000,
            76_000,
            1.0,
        );
        let idle_panel = integrate(&idle, &VecDeque::new(), SampleFacts::default());
        let loaded_panel = integrate(&loaded, &VecDeque::new(), SampleFacts::default());

        assert_eq!(3.0, idle_panel.gpu_energy_j);
        assert_eq!(70.0, loaded_panel.gpu_energy_j);
        // Average power is the counter's energy over the timed second, so it
        // agrees with the sampled peak in a window whose power held steady.
        assert_eq!(70.0, loaded_panel.avg_power_w);
        assert!(
            loaded_panel.avg_power_w > idle_panel.avg_power_w * 20.0,
            "loaded {} W must dwarf idle {} W",
            loaded_panel.avg_power_w,
            idle_panel.avg_power_w
        );
        assert_eq!(Some(3.32), idle_panel.sampled_mean_power_w);
        assert_eq!(Some(70.0), loaded_panel.sampled_mean_power_w);
        assert_eq!(Some(3.32), idle_panel.peak_power_w);
        assert_eq!(Some(70.0), loaded_panel.peak_power_w);
        assert_eq!(Some(0.0), idle_panel.sm_util_mean_pct);
        assert_eq!(Some(99.0), loaded_panel.sm_util_mean_pct);
        assert_eq!(Some(495.0), idle_panel.sm_clock_mean_mhz);
        assert_eq!(Some(3007.0), loaded_panel.sm_clock_mean_mhz);
        assert_eq!(Some(8), idle_panel.pstate_mode);
        assert_eq!(Some(0), loaded_panel.pstate_mode);
        assert_eq!(0x1, idle_panel.throttle_reasons);
        assert_eq!(0x4, loaded_panel.throttle_reasons);
        assert_eq!(2 * 1024 * 1024, idle_panel.vram_end_bytes);
        assert_eq!(15_100_000_000, loaded_panel.vram_peak_bytes);
        // The two panels must not be the same number in any dimension.
        assert_ne!(idle_panel, loaded_panel);
    }

    #[test]
    fn the_derived_columns_follow_the_counters() {
        let start = Instant::now();
        let end = start + Duration::from_secs(2);
        let mut first = reading(start, true, 1_000);
        let mut last = reading(end, true, 2_000);
        first.cpu_energy_uj = Some(10_000_000);
        last.cpu_energy_uj = Some(11_000_000);
        let window = window(first, last, 1_000, 141_000, 2.0);
        let facts = SampleFacts {
            tokens: 100,
            engine_bytes: Some(1_000_000_000),
        };
        let panel = integrate(&window, &VecDeque::new(), facts);
        assert_eq!(140.0, panel.gpu_energy_j);
        assert_eq!(Some(1.0), panel.cpu_energy_j);
        assert_eq!(Some(141.0), panel.total_energy_j);
        assert_eq!(70.0, panel.avg_power_w);
        assert_eq!(Some(1.4), panel.gpu_j_per_token);
        assert_eq!(Some(0.01), panel.cpu_j_per_token);
        assert_eq!(Some(10_000_000.0), panel.bytes_per_token);
        assert_eq!(Some(500_000_000.0), panel.achieved_bytes_per_second);
        let roofline = panel.pct_of_hbm_roofline.expect("roofline");
        assert!((roofline - 0.117_096).abs() < 1e-5, "{roofline}");
        let link = panel.pct_of_pcie_link.expect("link");
        let expected = 500_000_000.0 / PCIE_LINK_BYTES_PER_SECOND * 100.0;
        assert!((link - expected).abs() < 1e-9, "{link}");
        assert_eq!(Some(1.98), panel.gpu_busy_seconds);
    }

    #[test]
    fn a_window_without_tokens_reports_no_per_token_column() {
        let start = Instant::now();
        let end = start + Duration::from_secs(1);
        let window = window(
            reading(start, true, 1),
            reading(end, true, 1),
            0,
            100_000,
            1.0,
        );
        let panel = integrate(&window, &VecDeque::new(), SampleFacts::default());
        assert!(panel.gpu_j_per_token.is_none());
        assert!(panel.bytes_per_token.is_none());
        assert!(panel.achieved_bytes_per_second.is_none());
        assert!(panel.pct_of_hbm_roofline.is_none());
        assert!(panel.gpu_busy_seconds.is_some());
    }

    #[test]
    fn the_summary_refuses_a_column_below_six_windows() {
        let mut state = MeterState::new(None, 0, "test".to_owned(), None);
        let start = Instant::now();
        for index in 0..MIN_SAMPLES - 1 {
            let end = start + Duration::from_secs(index as u64 + 1);
            let window = window(
                reading(start, true, 1),
                reading(end, true, 1),
                0,
                100_000,
                1.0,
            );
            state.windows.push(integrate(
                &window,
                &VecDeque::new(),
                SampleFacts {
                    tokens: 1,
                    engine_bytes: None,
                },
            ));
        }
        let summary = EfficiencySummary::build(&state, None);
        assert_eq!(MIN_SAMPLES - 1, summary.windows);
        assert!(
            summary.gpu_energy_j.is_none(),
            "five windows are not a median"
        );
        assert!(
            summary
                .unavailable_fields
                .iter()
                .any(|note| note.contains("gpu_energy_j"))
        );

        let end = start + Duration::from_secs(MIN_SAMPLES as u64);
        let window = window(
            reading(start, true, 1),
            reading(end, true, 1),
            0,
            100_000,
            1.0,
        );
        state.windows.push(integrate(
            &window,
            &VecDeque::new(),
            SampleFacts {
                tokens: 1,
                engine_bytes: None,
            },
        ));
        let summary = EfficiencySummary::build(&state, None);
        assert_eq!(100.0, summary.gpu_energy_j.expect("six windows").median);
    }

    /// The tolerance, at the field level: six windows whose CPU package counter
    /// is unreadable - which is this box since kernel 7.0.0-48 made RAPL's
    /// `energy_uj` root-only - must leave the timed column intact and the CPU
    /// columns absent and named, and nothing else.
    #[test]
    fn a_window_without_a_package_counter_is_n_a_and_the_wall_survives() {
        let mut state = MeterState::new(None, 0, "test".to_owned(), None);
        for _ in 0..MIN_SAMPLES {
            state.windows.push(EfficiencySample {
                duration_s: 1.0,
                readings: 2,
                gpu_energy_j: 100.0,
                // The box's package counter is unreadable, so there is no CPU
                // energy, no total and no per-token pair - and no zero either.
                cpu_energy_j: None,
                total_energy_j: None,
                avg_power_w: 100.0,
                sampled_mean_power_w: Some(100.0),
                peak_power_w: Some(101.0),
                sm_util_mean_pct: Some(99.0),
                sm_util_max_pct: Some(100.0),
                mem_util_mean_pct: Some(61.0),
                mem_util_max_pct: Some(70.0),
                sm_clock_mean_mhz: Some(3_007.0),
                mem_clock_mean_mhz: Some(15_501.0),
                pstate_mode: Some(0),
                pstate_histogram: [2; PSTATE_STATES],
                throttle_reasons: 0,
                vram_start_bytes: 1_000,
                vram_end_bytes: 1_000,
                vram_peak_bytes: 1_000,
                tokens: 1,
                engine_bytes: Some(1_000_000),
                gpu_j_per_token: Some(100.0),
                cpu_j_per_token: None,
                total_j_per_token: None,
                bytes_per_token: Some(1_000_000.0),
                achieved_bytes_per_second: Some(1_000_000.0),
                pct_of_hbm_roofline: Some(0.000_234_2),
                pct_of_pcie_link: Some(0.014_17),
                gpu_busy_seconds: Some(0.99),
            });
        }
        let reason = "cannot read /sys/class/powercap/intel-rapl:0/energy_uj: Permission denied \
                      (os error 13)"
            .to_owned();
        let summary = EfficiencySummary::build(&state, Some(reason.clone()));

        assert_eq!(MIN_SAMPLES, summary.windows);
        // The columns that need the package counter are absent, and say `n/a`.
        assert!(summary.cpu_energy_j.is_none());
        assert!(summary.total_energy_j.is_none());
        assert!(summary.cpu_j_per_token.is_none());
        assert!(summary.total_j_per_token.is_none());
        // The wall and the GPU's own counter are untouched by it.
        assert_eq!(1.0, summary.duration_s.expect("the timed column").median);
        assert_eq!(100.0, summary.gpu_energy_j.expect("the GPU counter").median);
        assert!(summary.gpu_j_per_token.is_some());
        assert!(summary.bytes_per_token.is_some());
        // Every absent column is named, in block order, and no present one is.
        // These four are exactly what the package counter feeds, so this is the
        // whole difference a root-only `energy_uj` makes: no zero, no refusal.
        assert_eq!(
            vec![
                "cpu_energy_j",
                "total_energy_j",
                "cpu_j_per_token",
                "total_j_per_token"
            ],
            summary.unavailable_columns()
        );
        // The reason survives beside the notes, so a reader knows why.
        assert_eq!(Some(reason), summary.cpu_energy_unavailable);
        assert!(
            summary
                .unavailable_fields
                .iter()
                .any(|note| note == "cpu_energy_j: 0 finite value(s), a median needs 6"),
            "the note names the field and the shortfall: {:?}",
            summary.unavailable_fields
        );
    }

    #[test]
    fn the_summary_names_an_unavailable_counter() {
        let state = MeterState::new(None, 2, String::new(), Some("no nvml".to_owned()));
        let summary = EfficiencySummary::build(&state, None);
        assert_eq!(Some("no nvml".to_owned()), summary.unavailable);
        assert_eq!(0, summary.windows);
        assert!(summary.gpu_energy_j.is_none());
        assert!(summary.energy_audit.is_none());
        assert!(
            summary
                .unavailable_fields
                .iter()
                .any(|note| note.contains("energy_audit: the run was not bracketed"))
        );
    }

    /// A source that returns a scripted reading and advances the cumulative
    /// counter by a scripted amount per read.
    struct ScriptedSource {
        loaded: bool,
        energy_mj: AtomicU64,
        read_mw: u32,
    }

    impl ScriptedSource {
        fn new(read_mw: u32) -> ScriptedSource {
            ScriptedSource {
                loaded: read_mw > 10_000,
                energy_mj: AtomicU64::new(1_000),
                read_mw,
            }
        }
    }

    impl EfficiencySource for ScriptedSource {
        fn device_index(&self) -> u32 {
            3
        }

        fn device_name(&self) -> &str {
            "scripted"
        }

        fn read(&mut self) -> Result<EfficiencyReading, String> {
            let mut reading = reading(Instant::now(), self.loaded, 512);
            reading.power_mw = self.read_mw;
            Ok(reading)
        }

        fn energy_mj(&mut self) -> Result<u64, String> {
            Ok(self.energy_mj.fetch_add(100, Ordering::Relaxed))
        }

        fn cpu_energy_unavailable(&self) -> Option<String> {
            Some("scripted: no package counter".to_owned())
        }

        fn duplicate(&mut self) -> Result<Box<dyn EfficiencySource>, String> {
            Ok(Box::new(ScriptedSource::new(self.read_mw)))
        }
    }

    #[test]
    fn the_sampler_brackets_a_window_and_reports_its_own_cost() {
        let source = Box::new(ScriptedSource::new(70_000));
        let sampler = EfficiencySampler::start(source, Duration::from_millis(10));
        sampler.begin_run();
        let start = sampler.begin();
        thread::sleep(Duration::from_millis(35));
        sampler.end(
            start,
            Duration::from_millis(35),
            SampleFacts {
                tokens: 10,
                engine_bytes: Some(1_000),
            },
        );
        sampler.end_run();
        let summary = sampler.summary().expect("a summary");
        assert_eq!(1, summary.windows);
        assert_eq!(3, summary.device_index);
        assert_eq!("scripted", summary.device_name);
        assert_eq!(
            Some("scripted: no package counter".to_owned()),
            summary.cpu_energy_unavailable
        );
        let audit = summary.energy_audit.expect("the run is bracketed");
        // The window's two `energy_mj` reads are 100 mJ apart: 0.1 J.
        assert!((audit.sampled_j - 0.1).abs() < 1e-9, "{}", audit.sampled_j);
        assert!(summary.gpu_energy_j.is_none(), "one window is not a median");
        assert!(
            audit.arithmetic_consistent,
            "J/token × tokens is the counter delta"
        );
        assert!(summary.reads > 0, "the 10 Hz thread read at least once");
        assert!(summary.periodic_read_us_mean > 0.0);
        assert!(summary.bracket_read_us_mean > 0.0);
    }

    /// The live instrument: opens this box's device 0 through NVML and reads
    /// the cheap set for a few seconds. It asserts only what a management read
    /// can assert without a workload — the counters answer and the cumulative
    /// energy advances. The idle-versus-loaded ranges are the scripted test's
    /// claim and the GPU panel run's, not this one's; running this while another
    /// lane works is how the sampler is validated against a real load.
    ///
    /// Ignored by default because it needs this box's driver. Run it by hand:
    /// `cargo test -p inferno-host --lib perf::efficiency::tests::live_nvml --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "reads this box's GPU through NVML; run by hand with --ignored"]
    fn live_nvml_reads_the_device() {
        // The index and length are overridable so the sampler can be pointed at
        // the device a concurrent lane is using, for longer than five seconds.
        let index = std::env::var("INFERNO_LIVE_DEVICE")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        let mut source = NvmlSource::open(index)
            .unwrap_or_else(|error| panic!("NVML opens device {index}: {error}"));
        eprintln!(
            "live: {} (device {}), cpu counter: {}",
            source.device_name(),
            source.device_index(),
            source
                .cpu_energy_unavailable()
                .unwrap_or_else(|| "readable".to_owned())
        );
        let first = source.energy_mj().expect("the cumulative counter");
        let mut min_power = u32::MAX;
        let mut max_power = 0u32;
        let mut min_sm = u32::MAX;
        let mut max_sm = 0u32;
        let mut min_clock = u32::MAX;
        let mut max_clock = 0u32;
        let mut read_us = Vec::new();
        let mut power_sum_mw = 0u64;
        let reads: u32 = std::env::var("INFERNO_LIVE_READS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(50);
        // The first read pays NVML's lazy initialisation of the utilisation
        // counters; warm it up so the statistics are the steady-state cost.
        let _ = source.read().expect("the cheap counters");
        let capture_started = Instant::now();
        for _ in 0..reads {
            let read_started = Instant::now();
            let reading = source.read().expect("the cheap counters");
            read_us.push(read_started.elapsed().as_secs_f64() * 1e6);
            power_sum_mw = power_sum_mw.saturating_add(u64::from(reading.power_mw));
            min_power = min_power.min(reading.power_mw);
            max_power = max_power.max(reading.power_mw);
            min_sm = min_sm.min(reading.sm_util_pct);
            max_sm = max_sm.max(reading.sm_util_pct);
            min_clock = min_clock.min(reading.sm_clock_mhz);
            max_clock = max_clock.max(reading.sm_clock_mhz);
            std::thread::sleep(Duration::from_millis(100));
        }
        let capture_s = capture_started.elapsed().as_secs_f64();
        let last = source.energy_mj().expect("the cumulative counter");
        let counter_j = (last - first) as f64 / 1000.0;
        let mean_power_w = power_sum_mw as f64 / f64::from(reads) / 1000.0;
        let sampled_j = mean_power_w * capture_s;
        eprintln!(
            "live: counter {counter_j:.3} J over {capture_s:.3} s; 10 Hz power integral \
             {sampled_j:.3} J (mean {mean_power_w:.2} W), residual {:+.3} %",
            (sampled_j - counter_j) / counter_j * 100.0
        );
        let mut bracket_us = Vec::new();
        for _ in 0..5 {
            let started = Instant::now();
            let _ = source.read().expect("the cheap counters");
            let _ = source.energy_mj().expect("the cumulative counter");
            bracket_us.push(started.elapsed().as_secs_f64() * 1e6);
        }
        let bracket_mean: f64 = bracket_us.iter().sum::<f64>() / bracket_us.len() as f64;
        let periodic_mean: f64 = read_us.iter().sum::<f64>() / read_us.len() as f64;
        let periodic_max = read_us.iter().copied().fold(0.0f64, f64::max);
        let mut sorted = read_us.clone();
        sorted.sort_by(f64::total_cmp);
        let periodic_median = sorted[sorted.len() / 2];
        eprintln!(
            "live: energy {first} -> {last} mJ over {} ms, power {:.2}..{:.2} W, \
             sm util {min_sm}..{max_sm} %, sm clock {min_clock}..{max_clock} MHz, \
             periodic read {periodic_mean:.1} us mean / {periodic_median:.1} us median / \
             {periodic_max:.1} us max, \
             window bracket {bracket_mean:.1} us (energy counter is the cost)",
            reads * 100,
            f64::from(min_power) / 1000.0,
            f64::from(max_power) / 1000.0
        );
        assert!(last > first, "the cumulative energy counter must advance");
        assert!(max_power > 0, "power must be readable");
        assert!(max_clock > 0, "the SM clock must be readable");

        // The whole panel on six real bracketed windows: the same sampler
        // `perfbench` attaches, so this is what a scenario's panel integrates
        // against whatever this box is doing. Six windows because the summary
        // refuses a median from fewer.
        let sampler = EfficiencySampler::start(
            Box::new(NvmlSource::open(index).expect("NVML opens the device again")),
            Duration::from_millis(100),
        );
        sampler.begin_run();
        for _ in 0..MIN_SAMPLES {
            let window = sampler.begin();
            let window_started = Instant::now();
            std::thread::sleep(Duration::from_millis(500));
            sampler.end(
                window,
                window_started.elapsed(),
                SampleFacts {
                    tokens: 0,
                    engine_bytes: None,
                },
            );
        }
        sampler.end_run();
        let summary = sampler.summary().expect("the live panel");
        let energy = summary
            .gpu_energy_j
            .map(|spread| spread.median)
            .unwrap_or(0.0);
        let audit = summary.energy_audit.expect("the live audit");
        eprintln!(
            "live panel: {} windows, {:.3} J, avg {:.2} W, sampled {:.2} W, peak {:.2} W, \
             sm util mean {:.1} %, clock {:.0} MHz, pstate P{:?}, reads {}, bracket {:.1} us; \
             audit sampled {:.3} J of {:.3} J (gap {:.2} %), error {:?}",
            summary.windows,
            energy,
            summary.avg_power_w.map(|s| s.median).unwrap_or(0.0),
            summary
                .sampled_mean_power_w
                .map(|s| s.median)
                .unwrap_or(0.0),
            summary.peak_power_w.map(|s| s.median).unwrap_or(0.0),
            summary.sm_util_mean_pct.map(|s| s.median).unwrap_or(0.0),
            summary.sm_clock_mean_mhz.map(|s| s.median).unwrap_or(0.0),
            summary.pstate_mode,
            summary.reads,
            summary.bracket_read_us_mean,
            audit.sampled_j,
            audit.run_counter_j,
            audit.gap_fraction * 100.0,
            summary.last_error
        );
        assert_eq!(MIN_SAMPLES, summary.windows);
        assert!(energy > 0.0, "a loaded window must have energy");
        assert!(
            summary.sm_util_mean_pct.is_some(),
            "six windows must summarise the SM utilisation"
        );
        assert!(summary.reads > 1, "the 10 Hz thread must have read");
        assert!(
            audit.gap_fraction.abs() < 0.50,
            "the six windows should cover the run within 50 %, got {:.3}",
            audit.gap_fraction
        );
    }

    #[test]
    fn a_dropped_sampler_stops_its_thread() {
        let source = Box::new(ScriptedSource::new(3_320));
        let sampler = EfficiencySampler::start(source, Duration::from_millis(10));
        let shared = Arc::clone(&sampler.shared);
        drop(sampler);
        let state = lock(&shared);
        assert!(state.reads > 0, "the thread read before the stop");
        drop(state);
    }

    #[test]
    fn an_unavailable_sampler_produces_a_summary_with_a_reason() {
        let sampler = EfficiencySampler::unavailable(1, "no permission".to_owned());
        let summary = sampler.summary().expect("a summary");
        assert_eq!(Some("no permission".to_owned()), summary.unavailable);
        assert_eq!(0, summary.reads);
        assert!(summary.energy_audit.is_none());
        let start = sampler.begin();
        sampler.end(start, Duration::from_millis(1), SampleFacts::default());
        let summary = sampler.summary().expect("a summary");
        assert_eq!(0, summary.windows);
        assert_eq!(0, summary.panel_errors);
    }
}
