//! The machine-readable ledger: one JSON object per line, appended.
//!
//! A prose run log is not a ledger. This one records every attempt, including
//! the ones that reported nothing, so a later reader can tell "we did not run"
//! from "we ran and the median was refused". The fields are the ones the
//! campaign promised: scenario, git revisions, fingerprint hashes, sample
//! count, median/p10/p90, outcome and reason.
//!
//! The file is `.agents/perf/ledger.jsonl` and is git-ignored. One line per
//! append, compact JSON, `sync_data` before returning: a killed run must leave
//! its line behind.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::efficiency::EfficiencySummary;
use super::fingerprint::GitFingerprint;

/// Schema version of one ledger line. Bumped when a field's meaning changes.
///
/// * 1 — the timing line: scenario, revisions, fingerprints, samples, outcome.
/// * 2 — added `efficiency`, the panel of energy, power, utilisation, clocks and
///   the derived per-token columns. A schema-1 line has no panel and parses
///   with `efficiency: null`.
pub const LEDGER_SCHEMA: u32 = 2;

/// What happened to an attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The median/p10/p90 are present and the environment held.
    Reported,
    /// The run happened but must not be reported (fingerprint change, foreign
    /// tenant, too few samples).
    Void,
    /// The watchdog stopped the run.
    Killed,
    /// The GPU lock was held; no device was touched.
    Refused,
    /// Preparation or an internal step failed; no timing is meaningful.
    Failed,
}

/// One run's ledger line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerRecord {
    /// [`LEDGER_SCHEMA`].
    pub schema: u32,
    /// Unix seconds at append.
    pub timestamp_unix_s: u64,
    /// The named scenario.
    pub scenario: String,
    /// The linked core's version string.
    pub engine_version: String,
    /// The host crate's version.
    pub host_version: String,
    /// Source revisions.
    pub git: GitFingerprint,
    /// Fingerprint hash before the samples.
    pub fingerprint_before: Option<String>,
    /// Fingerprint hash after the samples.
    pub fingerprint_after: Option<String>,
    /// Timed samples requested.
    pub samples_requested: usize,
    /// Warm-up passes before the before-fingerprint.
    pub warmup: usize,
    /// Timed samples collected, in milliseconds.
    pub samples_ms: Vec<f64>,
    /// Median, present only when `outcome` is `reported`.
    pub median_ms: Option<f64>,
    /// 10th percentile, present only when `outcome` is `reported`.
    pub p10_ms: Option<f64>,
    /// 90th percentile, present only when `outcome` is `reported`.
    pub p90_ms: Option<f64>,
    /// How the attempt ended.
    pub outcome: Outcome,
    /// Why the run was voided, killed, refused or failed.
    pub void_reason: Option<String>,
    /// The named refusal/kill code, when there is one (`gpu-busy`,
    /// `memory-cap`, `too-few-samples`, ...).
    pub code: Option<String>,
    /// Largest RSS the watchdog saw.
    pub peak_rss_bytes: Option<u64>,
    /// Largest single-device VRAM the watchdog saw.
    pub peak_vram_bytes: Option<u64>,
    /// Watchdog polls whose memory probe failed.
    pub probe_errors: Option<u64>,
    /// The scenario's own counters for this run, rendered by the source: the
    /// fetch attribution a timing alone cannot carry (bytes moved, host
    /// assembly, fetch span/exposed/overlapped). Additive: a line written
    /// before this field existed still parses, and the field never changes the
    /// meaning of a timing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    /// The efficiency panel: one median/p10/p90 per field over the measured
    /// samples, with the sampler's own cost and the energy audit. `None` for a
    /// run without a meter, or one that never reached the samples; the field is
    /// `default` so schema-1 lines still parse.
    #[serde(default)]
    pub efficiency: Option<EfficiencySummary>,
}

impl LedgerRecord {
    /// The summary a reader may quote, or `None` when nothing was reported.
    pub fn timing(&self) -> Option<(f64, f64, f64)> {
        if self.outcome != Outcome::Reported {
            return None;
        }
        Some((self.median_ms?, self.p10_ms?, self.p90_ms?))
    }
}

/// Why a ledger line could not be written or read.
#[derive(Debug, thiserror::Error)]
pub enum LedgerError {
    /// The record did not serialise (a non-finite float, in practice).
    #[error("cannot serialise the ledger record: {0}")]
    Serialize(#[from] serde_json::Error),
    /// The file could not be opened or written.
    #[error("cannot write the ledger {path}: {source}")]
    Write {
        /// The ledger file.
        path: String,
        /// The OS error.
        source: io::Error,
    },
    /// The file could not be read back.
    #[error("cannot read the ledger {path}: {source}")]
    Read {
        /// The ledger file.
        path: String,
        /// The OS error.
        source: io::Error,
    },
    /// A line did not parse as a record.
    #[error("cannot parse ledger line {line} of {path}: {source}")]
    Parse {
        /// The ledger file.
        path: String,
        /// 1-based line number.
        line: usize,
        /// The parse error.
        source: serde_json::Error,
    },
}

/// Appends one record to `path`, creating the parent directory and the file.
pub fn append(path: &Path, record: &LedgerRecord) -> Result<(), LedgerError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| LedgerError::Write {
            path: path.display().to_string(),
            source,
        })?;
    }
    let line = serde_json::to_string(record)?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|source| LedgerError::Write {
            path: path.display().to_string(),
            source,
        })?;
    file.write_all(line.as_bytes())
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_data())
        .map_err(|source| LedgerError::Write {
            path: path.display().to_string(),
            source,
        })
}

/// Reads every record back, in file order.
pub fn read(path: &Path) -> Result<Vec<LedgerRecord>, LedgerError> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(path).map_err(|source| LedgerError::Read {
        path: path.display().to_string(),
        source,
    })?;
    let mut records = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record = serde_json::from_str(line).map_err(|source| LedgerError::Parse {
            path: path.display().to_string(),
            line: index + 1,
            source,
        })?;
        records.push(record);
    }
    Ok(records)
}

/// The current Unix time in seconds.
pub fn now_unix_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perf::test_support::TempDirectory;

    fn sample_record() -> LedgerRecord {
        LedgerRecord {
            schema: LEDGER_SCHEMA,
            timestamp_unix_s: 1_764_000_000,
            scenario: "forward".to_owned(),
            engine_version: "inferno test".to_owned(),
            host_version: "0.1.0".to_owned(),
            git: GitFingerprint {
                head: "0123456789abcdef".to_owned(),
                engine: "engine-tree".to_owned(),
                host: "host-tree".to_owned(),
            },
            fingerprint_before: Some("1111111111111111".to_owned()),
            fingerprint_after: Some("1111111111111111".to_owned()),
            samples_requested: 6,
            warmup: 1,
            samples_ms: vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
            median_ms: Some(12.5),
            p10_ms: Some(10.5),
            p90_ms: Some(14.5),
            outcome: Outcome::Reported,
            void_reason: None,
            code: None,
            peak_rss_bytes: Some(40_000_000_000),
            peak_vram_bytes: Some(16_000_000_000),
            probe_errors: Some(0),
            notes: None,
            efficiency: None,
        }
    }

    #[test]
    fn a_ledger_line_is_one_parseable_json_line() {
        let directory = TempDirectory::new("ledger");
        let path = directory.path().join("perf/ledger.jsonl");
        let record = sample_record();
        append(&path, &record).expect("the line appends");

        let text = std::fs::read_to_string(&path).expect("the ledger is readable");
        assert_eq!(1, text.lines().count(), "one record is one line");
        let parsed: serde_json::Value =
            serde_json::from_str(text.trim()).expect("the line is JSON");
        assert_eq!("forward", parsed["scenario"]);
        assert_eq!("reported", parsed["outcome"]);
        assert_eq!(6, parsed["samples_ms"].as_array().expect("samples").len());
        assert_eq!(12.5, parsed["median_ms"].as_f64().expect("median"));
        assert_eq!("1111111111111111", parsed["fingerprint_before"]);

        let read_back = read(&path).expect("the ledger reads back");
        assert_eq!(vec![record], read_back);
    }

    #[test]
    fn a_void_record_has_no_timing() {
        let mut record = sample_record();
        record.outcome = Outcome::Void;
        record.median_ms = None;
        record.p10_ms = None;
        record.p90_ms = None;
        record.void_reason = Some("fingerprint changed: devices[0].clock_khz".to_owned());
        assert!(record.timing().is_none());
        let line = serde_json::to_string(&record).expect("the record serialises");
        assert!(line.contains("\"outcome\":\"void\""));
        assert!(line.contains("\"median_ms\":null"));
    }

    #[test]
    fn a_schema_1_line_without_a_panel_still_parses() {
        let line = serde_json::to_string(&sample_record()).expect("the record serialises");
        let mut value: serde_json::Value = serde_json::from_str(&line).expect("the line is JSON");
        value["schema"] = serde_json::json!(1);
        value
            .as_object_mut()
            .expect("an object")
            .remove("efficiency");
        let parsed: LedgerRecord = serde_json::from_value(value).expect("a schema-1 line parses");
        assert_eq!(1, parsed.schema);
        assert!(parsed.efficiency.is_none());
    }
}
