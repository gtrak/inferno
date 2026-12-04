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
pub const LEDGER_SCHEMA: u32 = 3;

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

/// The id list a run measured, with the hash that makes it quotable.
///
/// The campaign rule (earned twice): every wall number carries its id list, the
/// way every quality number carries its chunk size. Two lanes' numbers were
/// incomparable for want of exactly this.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Study {
    /// Where the ids came from: a path, or the scenario's built-in default.
    pub source: String,
    /// How many ids.
    pub ids: usize,
    /// FNV-1a-64 over the ids' little-endian bytes, as hex.
    pub fnv1a64: String,
}

impl Study {
    /// The study for `ids`, attributed to `source`.
    pub fn of(source: impl Into<String>, ids: &[u32]) -> Self {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for id in ids {
            for byte in id.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        }
        Self {
            source: source.into(),
            ids: ids.len(),
            fnv1a64: format!("{hash:016x}"),
        }
    }
}

/// How a run stands against its time budget (the time-blindness skill).
///
/// A number without a budget is not reportable: `NoBudget` says so explicitly
/// rather than leaving a reader to assume the duration was expected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BudgetVerdict {
    /// Inside the expected duration.
    Within,
    /// Past `expected_ms`: diagnose, do not simply wait longer.
    ExceededExpected,
    /// Reached `cap_ms`: the operation is wedged or pathological, not slow.
    ExceededCap,
    /// No expectation exists for this run.
    NoBudget,
}

/// The expectation a run was judged against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Budget {
    /// Duration past which the run is a finding.
    pub expected_ms: Option<f64>,
    /// Duration at which continuing to wait is itself the error.
    pub cap_ms: Option<f64>,
    /// `measured`, `derived` or `unmeasured`, with the reason.
    pub source: String,
    /// How the run stood against it.
    pub verdict: BudgetVerdict,
}

impl Budget {
    /// Judges `elapsed_ms` against an expectation, or reports `NoBudget`.
    pub fn judge(
        expected_ms: Option<f64>,
        cap_ms: Option<f64>,
        source: &str,
        elapsed_ms: f64,
    ) -> Self {
        let verdict = match (expected_ms, cap_ms) {
            (None, None) => BudgetVerdict::NoBudget,
            (expected, cap) => {
                if cap.is_some_and(|cap| elapsed_ms >= cap) {
                    BudgetVerdict::ExceededCap
                } else if expected.is_some_and(|expected| elapsed_ms > expected) {
                    BudgetVerdict::ExceededExpected
                } else {
                    BudgetVerdict::Within
                }
            }
        };
        Self {
            expected_ms,
            cap_ms,
            source: source.to_owned(),
            verdict,
        }
    }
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
    /// Fingerprint hash before the samples: [`super::Fingerprint::compared_hash`],
    /// the digest of the fields `diff` compares, so a **reported** run carries
    /// two equal strings here by construction (I-100).
    pub fingerprint_before: Option<String>,
    /// Fingerprint hash after the samples, over the same compared fields.
    pub fingerprint_after: Option<String>,
    /// The **identity** hash of the capture before the samples:
    /// [`super::Fingerprint::hash`] over the whole struct, clock and load values
    /// included. It is a different kind of value from the pair above on purpose:
    /// an idle clock decay moves this one and not those, which is why it is not
    /// compared. `default` so schema-1 lines still parse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fingerprint_identity: Option<String>,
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
    /// The Zig core stamp this binary was built from (I-086). A number produced
    /// by a binary older than the core it links is a wrong number, and without
    /// this a reader cannot tell; `default` so older lines still parse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_stamp: Option<String>,
    /// The id list this run measured, with its hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub study: Option<Study>,
    /// The time expectation this run was judged against, and how it stood.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<Budget>,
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

    #[test]
    fn a_study_carries_its_count_and_hash() {
        let study = Study::of("plan.md", &[1, 2, 3]);
        assert_eq!(study.ids, 3);
        assert_eq!(study.source, "plan.md");
        assert_eq!(
            study.fnv1a64, "fd1f0f4381eb0395",
            "the study hash is a promise: two lanes quoting different lists must be visible"
        );
        assert_ne!(
            Study::of("plan.md", &[1, 2, 3]).fnv1a64,
            Study::of("plan.md", &[1, 2, 4]).fnv1a64,
            "an id change must change the hash"
        );
    }

    #[test]
    fn a_budget_verdict_says_what_a_reader_needs() {
        let within = Budget::judge(Some(100.0), Some(400.0), "measured", 99.0);
        assert_eq!(within.verdict, BudgetVerdict::Within);
        let over = Budget::judge(Some(100.0), Some(400.0), "measured", 250.0);
        assert_eq!(over.verdict, BudgetVerdict::ExceededExpected);
        let capped = Budget::judge(Some(100.0), Some(400.0), "measured", 400.0);
        assert_eq!(capped.verdict, BudgetVerdict::ExceededCap);
        let none = Budget::judge(None, None, "unmeasured", 1.0);
        assert_eq!(none.verdict, BudgetVerdict::NoBudget);
    }

    #[test]
    fn a_schema_two_line_still_parses_without_the_new_fields() {
        let mut value = serde_json::to_value(sample_record()).expect("a record serializes");
        let object = value.as_object_mut().expect("a record is an object");
        let _ = object.remove("core_stamp");
        let _ = object.remove("study");
        let _ = object.remove("budget");
        object.insert("schema".to_owned(), serde_json::json!(2));
        let record: LedgerRecord =
            serde_json::from_value(value).expect("an older line still parses");
        assert_eq!(record.schema, 2);
        assert!(record.core_stamp.is_none());
        assert!(record.study.is_none());
        assert!(record.budget.is_none());
    }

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
            fingerprint_identity: Some("2222222222222222".to_owned()),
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
            core_stamp: None,
            study: None,
            budget: None,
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
