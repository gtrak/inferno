//! `qualitygate`: the shipped engine measured in basalt's units, against
//! basalt's own BF16 base (lane DL).
//!
//! **The question this answers.** Every quality number in this repository so
//! far is in our units — a mean natural-text KL over 10 rows, a dPPL over
//! 2,103 ids. The user's bar (`.agents/design/quality-bar-is-basalt.md`) is a
//! *competitor's* number: basalt's served pack measures **KLD mean 0.05568**,
//! **same top-1 92.26 %**, **PPL 3.2894** against a BF16 base of 3.2733, over
//! 100 WikiText-2 chunks of 512 tokens at `T 3`. Until one of our arms is
//! measured in those units, no quantisation argument in this project —
//! including the int8-expert-activation one worth 63.2 % of the wall — can be
//! settled.
//!
//! **The base is the specification.** `--base` is
//! `/home/gary/opt/basalt/models/kld/flashnext-bf16-base.kld`, a llama.cpp
//! `--kl-divergence-base` file, and the arithmetic below is theirs
//! (`/home/gary/opt/basalt/git/include/basalt/program/ppl_gate.hpp`,
//! `PplGate::row`), reproduced term for term because a gate that computes a
//! slightly different quantity is not comparable to the number it is held
//! against:
//!
//! ```text
//! magic "_logits_" | u32 n_ctx | i32 n_vocab | i32 n_chunk
//! then n_ctx * n_chunk little-endian i32 token ids,
//! then per chunk the (n_ctx - 1 - n_ctx/2) scored rows, each
//!      f32 scale, f32 min_logp, n_vocab uint16 codes padded to an even count,
//! where a stored log-probability is `scale * code + min_logp`.
//! ```
//!
//! Scoring a chunk: its first `n_ctx/2` tokens are the prompt, and every
//! position `p` from `n_ctx/2` to `n_ctx - 2` is scored against the token it
//! predicts (`p + 1`). Per row: `nll = lse - lg[target]`, `nll_base =
//! -(scale*code[target] + min_logp)`, `kld = Σ_{logp_base > -16} exp(logp_base)
//! * (logp_base - lg[i] + lse)`, `same` = the two argmaxes agree, and `dlp` is
//! the base top-1's log-probability error. The report is KLD mean/median/p99/max,
//! same top-1, and ΔPPL — basalt's `tools/ppl_gate.py --report`, line for line.
//!
//! **Why the bytes are read rather than trusted.** The base's header is
//! checked against the file size exactly, so a truncated or differently shaped
//! base fails by name instead of scoring garbage, and `--self` proves the
//! reader and the scorer before either is pointed at 132 GB of checkpoint.
//!
//! # `--self`: the check that makes the gate a gate
//!
//! A gate that cannot reproduce its own baseline is not a gate. `--self` runs
//! two checks, both without a GPU:
//!
//! 1. **A synthetic fixture with a known answer.** 2 chunks of 8 tokens over a
//!    4,096-wide vocabulary, every row an *exactly normalised* distribution
//!    (`Σ exp = 1` to a part in 10^7), scored against itself. KLD must be ≈ 0
//!    (the gate refuses anything above 1e-5), top-1 must be 100 %, and
//!    `nll - nll_base` must be the row's own `lse`. A wrong row stride, chunk
//!    offset, id block or column order fails this.
//! 2. **The real base scored against itself.** KLD is **not** zero here and the
//!    reason is in the base, not the code: llama.cpp clips stored log-probabilities
//!    at −16 and leaves the clipped entries *at* −16, so a peaked row's
//!    `Σ exp` is ~1.027 rather than 1, and the scorer's `lse = log Σ exp lg` is
//!    that same surplus. The identity `kld == lse * Σ_{logp>-16} exp(logp)` is
//!    therefore the exact expected value, and `--self` asserts it per row. That
//!    residual is **the instrument's floor**, and it is what our KLD must be
//!    read against: basalt's 0.05568 carries the same floor.
//!
//! The fixture is what makes a self-comparison exactly zero-able; the real base
//! fixes the floor. `--self` prints both.
//!
//! # What it costs
//!
//! 100 chunks × 512 tokens is 51,200 tokens of prefill on the shipped arm,
//! plus the load. `rows.tsv` is written in basalt's own ten-column format, so
//! `python3 /home/gary/opt/basalt/git/tools/ppl_gate.py --report <out>/rows.tsv`
//! reads our rows with their own tool — the summary this binary prints mirrors
//! it, and the two agreeing is a check on the report as well as on the rows.
//!
//! # `--kld-t`: the batching bound, not the measurement
//!
//! `T` is tokens per forward **inside** a chunk, and the scoring rule above is
//! fixed by the base, so a larger `T` scores the same chunks and the same rows.
//! It is also the whole cost: an expert-fetch layer touches nearly all of its
//! 512 experts to serve 66 tokens, so the wire per token falls with `T` —
//! `T 66` is 8 forwards for a 512-token chunk and `T 512` is one. `--kld-t 0`
//! keeps `T` at the plan's logits window (`PrefillLimits::chunk_tokens`, 66 on
//! this build), which is **our** measurement condition and the number the bar
//! was set from; basalt's printed 0.05568 bar was measured under a different
//! condition — 100 chunks, **T=3 verify windows through the decode path, int8
//! KV** (INDEPENDENT-COMPARE-2026-12-17 §4) — so the two are parity within
//! ~0.001, not a like-for-like claim. A whole-chunk `T` is the cheap arm and is
//! only trusted while it agrees with `T 66` inside the margin the bar leaves
//! (0.0005 on the KLD mean). It is one forward because the engine bands the
//! head over the chunk's own activations — `PrefillLimits::chunk_tokens_max` is
//! the widest chunk it will take, not `chunk_tokens`, which is the window.
//!
//! The engine arm refuses to run without `INFERNO_GPU_LOCKED=1`, the same
//! discipline `tools/gate.sh` uses: a lane's co-tenant turns a resource refusal
//! into a "regression" (`.agents/runbook-gate.md`).
//! Measurement harness for basalt-compatible KLD. The scoring rule is
//! explicit index arithmetic over fixed 512-token chunks and 32-element
//! quantisation blocks; that spelling is deliberate, and the file opts out of
//! the style lints that would obscure it (`needless_range_loop`,
//! `chunks_exact_to_as_chunks`) and of two conversions clippy prefers spelled
//! differently (`manual_div_ceil`, `unnecessary_cast`) in code whose integer
//! widths are the point.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::chunks_exact_to_as_chunks)]
#![allow(clippy::manual_div_ceil)]
#![allow(clippy::unnecessary_cast)]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Mutex;
use std::time::Instant;

use clap::Parser;
use inferno_host::load::pipeline::{LoadOptions, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};

/// The magic `llama-perplexity --kl-divergence-base` writes.
const MAGIC: &[u8; 8] = b"_logits_";

/// Bytes before the id block: the magic and the three header words.
const HEADER_BYTES: u64 = 20;

/// The threshold below which the reference's own KLD sum drops a term. It is
/// `PplGate::row`'s `lb > -16.0f`, and it is also the value llama.cpp clipped
/// the stored log-probabilities at.
const KLD_FLOOR: f32 = -16.0;

/// basalt's served pack, the bar this gate measures against
/// (`.agents/design/quality-bar-is-basalt.md`).
const BASALT_KLD_MEAN: f64 = 0.05568;
const BASALT_SAME_TOP1: f64 = 92.26;
const BASALT_PPL: f64 = 3.2894;

/// The base PPL their pack report states for this base file. Reproducing it
/// from the `nll_base` column is the reader's non-vacuous check.
const BASALT_BASE_PPL: f64 = 3.2733;

/// The decoder layers every forward must cover, so a walk that stopped early
/// cannot be scored as if it were the model.
const LAYERS: u32 = 48;

/// The command line.
#[derive(Debug, Parser)]
#[command(
    name = "qualitygate",
    about = "KLD / same top-1 / PPL in basalt's units against a llama.cpp KL base"
)]
struct Cli {
    /// The llama.cpp KL-divergence base (`_logits_` header).
    #[arg(long, value_name = "PATH")]
    base: PathBuf,
    /// Directory for `rows.tsv`, `report.txt` and `verdict.txt`; created if absent.
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// Chunks to score; 0 is all of them.
    #[arg(long, default_value_t = 0, value_name = "N")]
    chunks: u32,
    /// Tokens per forward inside a chunk (our batching bound; basalt's `T` is
    /// its verify-window width). **0 means the plan's logits window**
    /// (`PrefillLimits::chunk_tokens`, 66 on this build), which is our
    /// measurement condition against basalt's 0.05568 bar (their own gate is
    /// T=3 verify windows through the decode path with int8 KV). `3` reproduces
    /// their verify-window width on our prefill path, not their path or KV.
    /// A larger T is one forward over more of the chunk — the same 100 chunks
    /// and the same scored rows, in fewer forwards — and may go up to the
    /// plan's `chunk_tokens_max`.
    #[arg(long, default_value_t = 0, value_name = "N")]
    kld_t: u32,
    /// Chunk-0 forwards run and discarded before the scored loop.
    #[arg(long, default_value_t = 0, value_name = "N")]
    warmup: usize,
    /// Context the plan is sized for.
    #[arg(long, default_value_t = 4096, value_name = "N")]
    context: u32,
    /// Score the base against itself instead of the engine (no GPU, no
    /// checkpoint): the reader and scorer proof.
    #[arg(long = "self")]
    self_check: bool,
    /// Print the summary of an existing rows.tsv and exit.
    #[arg(long, value_name = "PATH")]
    report: Option<PathBuf>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("qualitygate: {error}");
            ExitCode::from(1)
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    if let Some(path) = cli.report.as_deref() {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("{} does not read: {error}", path.display()))?;
        println!("{}", summarize(&text));
        return Ok(());
    }
    let base = Base::open(&cli.base)?;
    println!("{}", base.describe());
    if cli.self_check {
        return self_check(&base);
    }
    let out = cli
        .out
        .clone()
        .ok_or_else(|| "--out names the directory rows.tsv and report.txt go in".to_owned())?;
    score_engine(&cli, &base, &out)
}

// ---------------------------------------------------------------------------
// The base file
// ---------------------------------------------------------------------------

/// A llama.cpp KL-divergence base, validated against its own size.
///
/// **The size check is the reader's whole safety.** Every offset below is
/// derived from the three header words, and a base whose file is not exactly
/// `20 + n_chunk*n_ctx*4 + n_chunk*rows*row_bytes` bytes long is either a
/// different format or a truncated copy; both must fail here rather than score
/// whatever the offsets happen to land on.
struct Base {
    path: PathBuf,
    n_ctx: u32,
    n_vocab: u32,
    n_chunk: u32,
    /// Scored rows per chunk: `n_ctx - 1 - n_ctx/2`.
    rows: u32,
    /// Bytes per stored row: `(2*((n_vocab + 1)/2) + 4) * 2`.
    row_bytes: u64,
    /// Byte offset of the first stored row.
    logits_offset: u64,
    file: File,
}

impl Base {
    fn open(path: &Path) -> Result<Base, String> {
        let file = File::open(path)
            .map_err(|error| format!("{} does not open: {error}", path.display()))?;
        let size = file
            .metadata()
            .map_err(|error| format!("{} has no metadata: {error}", path.display()))?
            .len();
        let mut header = [0u8; HEADER_BYTES as usize];
        read_exact_at(&file, 0, &mut header)?;
        if &header[..8] != MAGIC {
            return Err(format!(
                "{} is not a llama.cpp KL-divergence base: the first eight bytes are {:?}, not \
                 {:?}",
                path.display(),
                &header[..8],
                MAGIC
            ));
        }
        let n_ctx = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        let n_vocab = i32::from_le_bytes([header[12], header[13], header[14], header[15]]);
        let n_chunk = i32::from_le_bytes([header[16], header[17], header[18], header[19]]);
        if n_ctx < 4 || n_vocab <= 0 || n_chunk <= 0 {
            return Err(format!(
                "{} header is n_ctx {n_ctx}, n_vocab {n_vocab}, n_chunk {n_chunk}: every field \
                 must be positive and n_ctx at least 4",
                path.display()
            ));
        }
        let n_vocab = u32::try_from(n_vocab).map_err(|_| "n_vocab is not a u32".to_owned())?;
        let n_chunk = u32::try_from(n_chunk).map_err(|_| "n_chunk is not a u32".to_owned())?;
        let rows = n_ctx - 1 - n_ctx / 2;
        let row_u16 = u64::from(2 * ((n_vocab + 1) / 2) + 4);
        let row_bytes = row_u16 * 2;
        let logits_offset = HEADER_BYTES + u64::from(n_chunk) * u64::from(n_ctx) * 4;
        let expected = logits_offset + u64::from(n_chunk) * u64::from(rows) * row_bytes;
        if size != expected {
            return Err(format!(
                "{} is {size} bytes but its header (n_ctx {n_ctx}, n_vocab {n_vocab}, n_chunk \
                 {n_chunk}) describes {expected}: {rows} scored rows of {row_bytes} B per chunk. \
                 Refusing to score a base whose offsets and size disagree",
                path.display()
            ));
        }
        Ok(Base {
            path: path.to_path_buf(),
            n_ctx,
            n_vocab,
            n_chunk,
            rows,
            row_bytes,
            logits_offset,
            file,
        })
    }

    fn describe(&self) -> String {
        format!(
            "base {}: n_ctx {}  n_vocab {}  n_chunk {}  rows/chunk {}  {} B/row  logits at {}  \
             size {} B",
            self.path.display(),
            self.n_ctx,
            self.n_vocab,
            self.n_chunk,
            self.rows,
            self.row_bytes,
            self.logits_offset,
            self.logits_offset + u64::from(self.n_chunk) * u64::from(self.rows) * self.row_bytes,
        )
    }

    /// The first scored position in a chunk: `n_ctx/2`. The chunk's first
    /// `n_ctx/2 + 1` tokens are its prompt.
    fn first_position(&self) -> u32 {
        self.n_ctx / 2
    }

    /// The rows a chunk contributes: positions `n_ctx/2 ..= n_ctx - 2`.
    fn positions(&self) -> Vec<u32> {
        (self.first_position()..=self.n_ctx - 2).collect()
    }

    /// Chunk `chunk`'s `n_ctx` evaluation tokens.
    fn ids(&self, chunk: u32) -> Result<Vec<u32>, String> {
        if chunk >= self.n_chunk {
            return Err(format!("chunk {chunk} is past the base's {}", self.n_chunk));
        }
        let mut raw = vec![0u8; self.n_ctx as usize * 4];
        let offset = HEADER_BYTES + u64::from(chunk) * u64::from(self.n_ctx) * 4;
        read_exact_at(&self.file, offset, &mut raw)?;
        let mut ids = Vec::with_capacity(raw.len() / 4);
        for word in raw.chunks_exact(4) {
            let id = i32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            let id = u32::try_from(id)
                .map_err(|_| format!("chunk {chunk} holds the negative token id {id}"))?;
            if id >= self.n_vocab {
                return Err(format!(
                    "chunk {chunk} holds token id {id}, past the base's {} vocabularies",
                    self.n_vocab
                ));
            }
            ids.push(id);
        }
        Ok(ids)
    }

    /// Every stored row of `chunk`, contiguous: `rows * row_bytes`.
    fn chunk_rows(&self, chunk: u32) -> Result<Vec<u8>, String> {
        if chunk >= self.n_chunk {
            return Err(format!("chunk {chunk} is past the base's {}", self.n_chunk));
        }
        let bytes = u64::from(self.rows) * self.row_bytes;
        let bytes =
            usize::try_from(bytes).map_err(|_| "a chunk does not fit a usize".to_owned())?;
        let mut block = vec![0u8; bytes];
        let offset = self.logits_offset + u64::from(chunk) * u64::from(self.rows) * self.row_bytes;
        read_exact_at(&self.file, offset, &mut block)?;
        Ok(block)
    }

    /// Row `r` of a chunk block: its two header floats and its codes.
    fn row<'a>(&self, block: &'a [u8], r: u32) -> Result<StoredRow<'a>, String> {
        let start = r as usize * self.row_bytes as usize;
        let end = start + self.row_bytes as usize;
        let bytes = block
            .get(start..end)
            .ok_or_else(|| format!("row {r} is not inside a {}-B block", block.len()))?;
        Ok(StoredRow {
            scale: f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            floor: f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            codes: &bytes[8..8 + self.n_vocab as usize * 2],
        })
    }
}

/// One stored row: the two header floats and the `n_vocab` codes.
struct StoredRow<'a> {
    scale: f32,
    floor: f32,
    codes: &'a [u8],
}

impl StoredRow<'_> {
    /// The stored log-probability of vocabulary entry `i`: `scale * code +
    /// floor`, in `f32` exactly as their reader computes it.
    fn logp(&self, i: usize) -> f32 {
        self.scale * f32::from(self.code(i)) + self.floor
    }

    fn code(&self, i: usize) -> u16 {
        u16::from_le_bytes([self.codes[2 * i], self.codes[2 * i + 1]])
    }

    /// The whole decoded row: what a bit-identical "ours" is.
    fn logps(&self) -> Vec<f32> {
        (0..self.codes.len() / 2).map(|i| self.logp(i)).collect()
    }
}

fn read_exact_at(file: &File, offset: u64, into: &mut [u8]) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(into, offset)
        .map_err(|error| format!("reading {offset}..+{} failed: {error}", into.len()))
}

// ---------------------------------------------------------------------------
// The scorer — basalt's `PplGate::row`, term for term
// ---------------------------------------------------------------------------

/// One scored position, in the ten columns their `rows.tsv` carries.
#[derive(Debug, Clone, Copy, Default)]
struct Scored {
    nll: f64,
    nll_base: f64,
    kld: f64,
    same: bool,
    top: u32,
    top_base: u32,
    dlogp: f64,
    /// `max + log Σ exp(lg - max)` over our row, kept so `--self` can assert
    /// the identity the instrument's floor rests on.
    lse: f64,
    /// `Σ_{logp_base > -16} exp(logp_base)`: the reference mass the KLD sums.
    base_mass: f64,
}

/// Scores one position of `ours` (one logits row, raw and unnormalised) against
/// one stored reference row.
///
/// Every expression is theirs: the `f32` exponentials, the `f64` accumulator,
/// the `Σ p_base (log p_base - log q)` whose `exp(logp_base)` weight is *not*
/// renormalised, and the `> -16` cutoff. The base top-1 resolves ties toward
/// index 0 the way their loop does.
fn score_position(ours: &[f32], row: &StoredRow<'_>, target: u32) -> Result<Scored, String> {
    let vocab = ours.len();
    if row.codes.len() != vocab * 2 {
        return Err(format!(
            "the reference row holds {} codes against {vocab} logits",
            row.codes.len() / 2
        ));
    }
    let target = target as usize;
    if target >= vocab {
        return Err(format!(
            "the target {target} is past the {vocab} vocabularies"
        ));
    }
    let mut top = 0usize;
    for i in 1..vocab {
        if ours[i] > ours[top] {
            top = i;
        }
    }
    let max = ours[top];
    let mut sum = 0.0f64;
    for value in ours {
        sum += f64::from((*value - max).exp());
    }
    let lse = max + (sum.ln() as f32);
    // `const double nll = lse - lg[tgt]`: an f32 subtraction then a widening,
    // which is not the same rounding as doing it in f64.
    let nll = f64::from(lse - ours[target]);
    let mut top_base = 0usize;
    let mut base_max = 0.0f32;
    let mut kld = 0.0f64;
    let mut base_mass = 0.0f64;
    for i in 0..vocab {
        let lb = row.logp(i);
        if i == 0 || lb > base_max {
            base_max = lb;
            top_base = i;
        }
        if lb > KLD_FLOOR {
            let weight = f32::exp(lb);
            // `kld += std::exp(lb) * (lb - lg[i] + lse)`: an f32 product widened
            // into the f64 accumulator.
            kld += f64::from(weight * (lb - ours[i] + lse));
            base_mass += f64::from(weight);
        }
    }
    let nll_base = -f64::from(row.scale * f32::from(row.code(target)) + row.floor);
    let dlogp = ((f64::from(ours[top_base]) - f64::from(lse)) - f64::from(base_max)).abs();
    Ok(Scored {
        nll,
        nll_base,
        kld,
        same: top == top_base,
        top: u32::try_from(top).map_err(|_| "a top-1 does not fit a u32".to_owned())?,
        top_base: u32::try_from(top_base).map_err(|_| "a top-1 does not fit a u32".to_owned())?,
        dlogp,
        lse: f64::from(lse),
        base_mass,
    })
}

/// One line of `rows.tsv`, in their column order, so their own `--report` reads
/// it.
fn line(chunk: u32, pos: u32, target: u32, scored: &Scored) -> String {
    format!(
        "{chunk}\t{pos}\t{target}\t{:.6}\t{:.6}\t{:.7e}\t{}\t{}\t{}\t{:.6}",
        scored.nll,
        scored.nll_base,
        scored.kld,
        u8::from(scored.same),
        scored.top,
        scored.top_base,
        scored.dlogp
    )
}

// ---------------------------------------------------------------------------
// The report — basalt's `summary()`, line for line
// ---------------------------------------------------------------------------

/// `python3 tools/ppl_gate.py --report rows.tsv`, reproduced so a run prints its
/// own verdict in their arithmetic and the two can be compared.
///
/// Their tool reads the *printed* rows, so this does too: a summary computed
/// from raw values would differ from theirs in the sixth decimal, and that
/// difference would be ours rather than theirs.
fn summarize(text: &str) -> String {
    let mut nll: Vec<f64> = Vec::new();
    let mut nllb: Vec<f64> = Vec::new();
    let mut kld: Vec<f64> = Vec::new();
    let mut dlp: Vec<f64> = Vec::new();
    let mut same = 0u64;
    let mut chunks = std::collections::BTreeSet::new();
    for row in text.lines() {
        let field: Vec<&str> = row.split('\t').collect();
        if field.len() < 10 {
            continue;
        }
        let parse = |i: usize| field[i].parse::<f64>().unwrap_or_default();
        chunks.insert(field[0]);
        nll.push(parse(3));
        nllb.push(parse(4));
        kld.push(parse(5));
        dlp.push(parse(9));
        same += field[6].parse::<u64>().unwrap_or_default();
    }
    let n = nll.len();
    if n == 0 {
        return "no rows".to_owned();
    }
    let mean = |values: &[f64]| values.iter().sum::<f64>() / n as f64;
    let mut sorted = kld.clone();
    sorted.sort_by(f64::total_cmp);
    // `int(round(q * (n - 1)))` in their tool, and Python's `round` breaks a tie
    // to even: at n 510 the median is index 254, not 255, and the two are
    // different rows. `round_ties_even` is what makes the two reports agree.
    let pct = |q: f64| sorted[(((q * (n - 1) as f64).round_ties_even()) as usize).min(n - 1)];
    let mn = mean(&nll);
    let variance = nll.iter().map(|value| value * value).sum::<f64>() / n as f64 - mn * mn;
    let se = (variance.max(0.0) / (n - 1).max(1) as f64).sqrt();
    let base = mean(&nllb);
    format!(
        "chunks {}  rows {n}\n\
         PPL {:.4} +/- {:.4}   base PPL {:.4}   ln(PPL/base) {:.5}\n\
         KLD mean {:.5}  median {:.5}  p99 {:.4}  max {:.4}\n\
         same top-1 {:.2}%   mean |dlogp| of the base top-1 {:.5}",
        chunks.len(),
        mn.exp(),
        mn.exp() * se,
        base.exp(),
        mn - base,
        mean(&kld),
        pct(0.5),
        pct(0.99),
        sorted[n - 1],
        100.0 * same as f64 / n as f64,
        mean(&dlp),
    )
}

/// The numbers a verdict needs, read back out of a summary's text.
struct Verdict {
    kld_mean: f64,
    median: f64,
    p99: f64,
    max: f64,
    top1: f64,
    ppl: f64,
    base_ppl: f64,
    /// `ln(PPL/base)`: the ΔPPL a different chunk count cannot inflate, and
    /// therefore the only PPL column that is comparable across chunk counts.
    ln_ppl: f64,
}

fn verdict_of(text: &str) -> Result<Verdict, String> {
    let mut verdict = Verdict {
        kld_mean: f64::NAN,
        median: f64::NAN,
        p99: f64::NAN,
        max: f64::NAN,
        top1: f64::NAN,
        ppl: f64::NAN,
        base_ppl: f64::NAN,
        ln_ppl: f64::NAN,
    };
    for row in text.lines() {
        let words: Vec<&str> = row.split_whitespace().collect();
        let number = |at: usize| -> Result<f64, String> {
            words
                .get(at)
                .ok_or_else(|| format!("no field {at} in {row:?}"))?
                .trim_end_matches('%')
                .parse::<f64>()
                .map_err(|error| format!("{row:?} field {at} is not a number: {error}"))
        };
        match words.first().copied() {
            Some("PPL") => {
                verdict.ppl = number(1)?;
                let at = words
                    .iter()
                    .position(|word| *word == "base")
                    .ok_or_else(|| format!("no base PPL in {row:?}"))?;
                verdict.base_ppl = number(at + 2)?;
                let ln = words
                    .iter()
                    .position(|word| *word == "ln(PPL/base)")
                    .ok_or_else(|| format!("no ln(PPL/base) in {row:?}"))?;
                verdict.ln_ppl = number(ln + 1)?;
            }
            Some("KLD") => {
                verdict.kld_mean = number(2)?;
                let median = words
                    .iter()
                    .position(|word| *word == "median")
                    .ok_or_else(|| format!("no median in {row:?}"))?;
                verdict.median = number(median + 1)?;
                let p99 = words
                    .iter()
                    .position(|word| *word == "p99")
                    .ok_or_else(|| format!("no p99 in {row:?}"))?;
                verdict.p99 = number(p99 + 1)?;
                verdict.max = number(words.len() - 1)?;
            }
            Some("same") => verdict.top1 = number(2)?,
            _ => {}
        }
    }
    if verdict.kld_mean.is_nan() || verdict.top1.is_nan() || verdict.ppl.is_nan() {
        return Err(format!("the summary does not parse:\n{text}"));
    }
    Ok(verdict)
}

// ---------------------------------------------------------------------------
// `--self`
// ---------------------------------------------------------------------------

/// The reader and the scorer, proved before either is pointed at the engine.
fn self_check(base: &Base) -> Result<(), String> {
    fixture_check()?;
    base_against_itself(base)?;
    println!("\nSELF CHECK: both arms passed");
    Ok(())
}

/// A synthetic base with a known answer, scored against itself.
///
/// **The numbers are chosen so the exact answer is zero.** Every row is a
/// distribution over 4,096 entries whose `exp(logp)` values are exact powers of
/// two that sum to one — 1,024 entries at `2^-11`, 1,024 at `2^-12` and 2,048 at
/// `2^-13` = 0.5 + 0.25 + 0.25 — stored with `scale = ln 2` and
/// `floor = -16 ln 2`, so a code `c` decodes to `2^(c - 16)`. Scoring such a row
/// against itself must give `kld = 0`, `same` on every row and
/// `nll - nll_base = lse = 0`, to within the ulps of `expf`.
///
/// A wrong row stride, a wrong id block, a chunk offset that drifts, a column
/// order that differs from theirs, or a scorer that does not cancel its own
/// normaliser is a nonzero KLD here.
fn fixture_check() -> Result<(), String> {
    const N_CTX: u32 = 8;
    const N_VOCAB: u32 = 4_096;
    const N_CHUNK: u32 = 2;
    const ROWS: u32 = N_CTX - 1 - N_CTX / 2;
    let directory =
        std::env::temp_dir().join(format!("inferno-qualitygate-{}", std::process::id()));
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("cannot make {}: {error}", directory.display()))?;
    let path = directory.join("fixture.kld");
    let ln2 = std::f32::consts::LN_2;
    let row_u16 = 2 * ((N_VOCAB + 1) / 2) + 4;
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&N_CTX.to_le_bytes());
    bytes.extend_from_slice(&(N_VOCAB as i32).to_le_bytes());
    bytes.extend_from_slice(&(N_CHUNK as i32).to_le_bytes());
    // Position `p`'s stored row is scored against token `p + 1`, so the id list
    // has to hold `n_ctx-1`; the values are arbitrary but in-vocabulary.
    for chunk in 0..N_CHUNK {
        for position in 0..N_CTX {
            let id = (chunk * N_CTX + position + 1) % 17;
            bytes.extend_from_slice(&(id as i32).to_le_bytes());
        }
    }
    for _ in 0..N_CHUNK * ROWS {
        bytes.extend_from_slice(&ln2.to_le_bytes());
        bytes.extend_from_slice(&(-16.0f32 * ln2).to_le_bytes());
        for i in 0..row_u16 - 4 {
            let code: u16 = match i as u32 {
                0..=1023 => 5,
                1024..=2047 => 4,
                _ => 3,
            };
            bytes.extend_from_slice(&code.to_le_bytes());
        }
    }
    std::fs::write(&path, &bytes)
        .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    let base = Base::open(&path)?;
    let mut rows = String::new();
    let mut worst_kld = 0.0f64;
    let mut worst_identity = 0.0f64;
    let mut worst_nll = 0.0f64;
    let mut agreement = 0u32;
    let mut count = 0u32;
    for chunk in 0..base.n_chunk {
        let ids = base.ids(chunk)?;
        let block = base.chunk_rows(chunk)?;
        for r in 0..base.rows {
            let row = base.row(&block, r)?;
            let ours = row.logps();
            let position = base.first_position() + r;
            let target = ids[(position + 1) as usize];
            let scored = score_position(&ours, &row, target)?;
            rows.push_str(&line(chunk, position, target, &scored));
            rows.push('\n');
            worst_kld = worst_kld.max(scored.kld.abs());
            worst_identity = worst_identity.max((scored.kld - scored.lse * scored.base_mass).abs());
            worst_nll = worst_nll.max((scored.nll - scored.nll_base).abs());
            agreement += u32::from(scored.same);
            count += 1;
        }
    }
    // `Σ exp` here is 1 to a part in 10^7 (an `f32 exp` of an `f32 -k ln 2` is
    // not exactly `2^-k`), so the bound is 1e-5: 5.5e3 times below the 0.05568
    // bar, i.e. no wrong shape can hide under it.
    if worst_kld > 1e-5 {
        return Err(format!(
            "SELF fixture: the base against itself gives KLD {worst_kld:.3e} on rows whose Σ exp \
             is 1.0, so the reference row, the chunk offset or the scoring arithmetic is wrong"
        ));
    }
    if worst_identity > 1e-12 {
        return Err(format!(
            "SELF fixture: kld differs from lse * Σexp by {worst_identity:.3e} where the row is \
             scored against itself, so the KLD accumulator is not their formula"
        ));
    }
    if worst_nll > 1e-5 {
        return Err(format!(
            "SELF fixture: |nll - nll_base| is {worst_nll:.3e} on a normalised row, so the \
             normaliser or the target index is wrong"
        ));
    }
    if agreement != count {
        return Err(format!(
            "SELF fixture: top-1 agreement is {agreement}/{count}, not all of them"
        ));
    }
    println!(
        "SELF fixture ({count} rows over {N_VOCAB} entries, {N_CHUNK} chunks of {N_CTX} ids): the \
         base against itself is KLD max {worst_kld:.3e} (bound 1e-5), same top-1 {agreement}/{count} \
         (100.00%), |nll - nll_base| max {worst_nll:.3e}, |kld - lse*Σexp| max \
         {worst_identity:.3e}. This is the exact-zero arm: the rows are normalised, so the \
         scorer's own lse is zero and the KLD cancels."
    );
    println!(
        "{}",
        summarize(&rows).lines().collect::<Vec<_>>().join("\n  ")
    );
    std::fs::remove_dir_all(&directory).ok();
    Ok(())
}

/// The real base scored against itself: the instrument's floor, and the
/// identity that predicts it exactly.
///
/// KLD is **not** zero here, and the base is why: llama.cpp clips a stored
/// log-probability at −16 and leaves the clipped entries *at* −16, so a peaked
/// row's `Σ exp` is ~1.027 rather than 1 and the scorer's `lse` is that same
/// surplus. The exact expected value is therefore
/// `lse * Σ_{logp > -16} exp(logp)`, asserted here per row; a shape error would
/// break the identity, and the residual is the number our engine's KLD must be
/// read against.
fn base_against_itself(base: &Base) -> Result<(), String> {
    let mut rows = String::new();
    let mut agreement = 0u32;
    let mut count = 0u32;
    let mut worst_identity = 0.0f64;
    let mut worst_nll = 0.0f64;
    let mut mass = 0.0f64;
    let mut total_mass = 0.0f64;
    for chunk in 0..base.n_chunk {
        let ids = base.ids(chunk)?;
        let block = base.chunk_rows(chunk)?;
        for r in 0..base.rows {
            let row = base.row(&block, r)?;
            let ours = row.logps();
            let position = base.first_position() + r;
            let target = ids[(position + 1) as usize];
            let scored = score_position(&ours, &row, target)?;
            rows.push_str(&line(chunk, position, target, &scored));
            rows.push('\n');
            // `kld = Σ exp(lb)(lb - lg + lse)` with `lg == lb` is `lse * Σ exp(lb)`.
            worst_identity = worst_identity.max((scored.kld - scored.lse * scored.base_mass).abs());
            // `nll - nll_base` is the row's own lse when ours is the stored row.
            worst_nll = worst_nll.max((scored.nll - scored.nll_base - scored.lse).abs());
            agreement += u32::from(scored.same);
            count += 1;
            mass += scored.base_mass;
            total_mass += scored.lse.exp();
        }
    }
    if count == 0 {
        return Err("SELF: the base has no rows to score".to_owned());
    }
    if agreement != count {
        return Err(format!(
            "SELF base: top-1 agreement is {agreement}/{count} against its own rows, so the two \
             argmaxes are not over the same vocabulary"
        ));
    }
    // The identity is exact algebra, but the accumulator sums 248,320 f32-rounded
    // products, so it holds to ~1e-9 of a 0.02-scale number (measured 1.109e-9).
    // 1e-6 is 10^3 times looser than that and still 50 times tighter than the
    // fifth decimal the report prints, so a real decode error cannot hide in it.
    if worst_identity > 1e-6 {
        return Err(format!(
            "SELF base: kld differs from lse * Σexp by {worst_identity:.3e} on a row scored \
             against itself, so the reference decode or the KLD accumulator is wrong"
        ));
    }
    if worst_nll > 1e-6 {
        return Err(format!(
            "SELF base: |nll - nll_base - lse| is {worst_nll:.3e}, so the normaliser or the target \
             index is wrong"
        ));
    }
    let summary = summarize(&rows);
    let verdict = verdict_of(&summary)?;
    // 3.2733 is the base PPL the pack report states for this file. Reproducing
    // it from the nll_base column proves the header, the id block and the row
    // stride agree with their tool; a shifted stride would read another chunk's
    // rows and land somewhere else.
    if (verdict.base_ppl - BASALT_BASE_PPL).abs() > 5e-4 {
        return Err(format!(
            "SELF base: base PPL is {:.5} against the published {BASALT_BASE_PPL}, so the ids, the \
             chunk offsets or the row stride disagree with their tool",
            verdict.base_ppl
        ));
    }
    println!(
        "SELF base ({count} rows, {} chunks): the base against itself is same top-1 \
         {agreement}/{count} (100.00%), KLD mean {:.6}, max |kld - lse*Σexp| {worst_identity:.3e}, \
         max |nll - nll_base - lse| {worst_nll:.3e}, base PPL {:.4} (published {BASALT_BASE_PPL}).\n\
         The residual {:.6} is NOT a shape error: llama.cpp clips stored log-probabilities at -16 \
         and leaves the clipped entries at -16, so a peaked row's Σexp over the whole vocabulary is \
         {:.5} while the mass the KLD sums (> -16) is {:.5}; the scorer's lse is that surplus and \
         the residual is lse x that mass. It is the floor every KLD on this base carries — basalt's \
         0.05568 included, so the comparison is like for like.",
        base.n_chunk,
        verdict.kld_mean,
        verdict.base_ppl,
        verdict.kld_mean,
        total_mass / count as f64,
        mass / count as f64,
    );
    println!("{}", summary.lines().collect::<Vec<_>>().join("\n  "));
    Ok(())
}

// ---------------------------------------------------------------------------
// The engine arm
// ---------------------------------------------------------------------------

/// Scores every chunk of the base through the shipped engine.
fn score_engine(cli: &Cli, base: &Base, out: &Path) -> Result<(), String> {
    // The lock marker is `GPU_LOCK_HELD`, which `tools/gpu-lock.sh` exports; the
    // old `INFERNO_GPU_LOCKED` name is still accepted because a binary built
    // before the rename is a binary someone may still be holding, and refusing a
    // held lock is a false negative that reads as a refusal to measure. Neither
    // name is a way around the lock: the wrapper holds the flock and the child
    // inherits it, so this is a cheap assertion that the wrapper was used.
    let held = ["GPU_LOCK_HELD", "INFERNO_GPU_LOCKED"]
        .iter()
        .any(|name| std::env::var(name).as_deref() == Ok("1"));
    if !held {
        return Err(
            "no lock held — run this as: tools/gpu-lock.sh <path>/qualitygate ... (tools/gate.sh \
             refuses the same way: a measurement beside a co-tenant is unattributable)"
                .to_owned(),
        );
    }
    let Some(directory) = checkpoint_directory() else {
        return Err(
            "INFERNO_MODEL_DIR must name a checkpoint directory with model.safetensors.index.json"
                .to_owned(),
        );
    };
    if std::env::var("INFERNO_SHARD_LOAD").as_deref() != Ok("1") {
        return Err(
            "set INFERNO_SHARD_LOAD=1 to copy the ~132 GB checkpoint across four ranks".to_owned(),
        );
    }
    std::fs::create_dir_all(out)
        .map_err(|error| format!("cannot make {}: {error}", out.display()))?;
    let started = Instant::now();

    let mut plan = Session::open(&directory, cli.context)
        .map_err(|error| format!("cannot open the checkpoint plan: {error}"))?;
    let rank_count = plan.rank_count();
    if rank_count == 0 {
        return Err("the plan opened no ranks".to_owned());
    }
    let mut devices: Vec<DeviceSession> = (0..rank_count)
        .map(DeviceSession::open)
        .collect::<Result<_, _>>()
        .map_err(|error| format!("cannot open a device session: {error}"))?;
    let load_started = Instant::now();
    let load = load_with(
        &mut plan,
        &directory,
        &LoadOptions::replica(cli.context),
        &mut devices,
    )
    .map_err(|error| format!("the checkpoint load failed: {error}"))?;
    let copies = load
        .ranks
        .first()
        .ok_or_else(|| "rank 0 was not loaded".to_owned())?
        .copies
        .clone();
    let mut model = LoadedModel::open(&plan, &mut devices[0], 0, &copies)
        .map_err(|error| format!("the loaded model did not bind: {error}"))?;
    let load_seconds = load_started.elapsed().as_secs_f64();

    let limits = model
        .prefill_limits()
        .map_err(|error| format!("the prefill limits are unavailable: {error}"))?;
    if limits.vocab != base.n_vocab {
        return Err(format!(
            "the engine's vocabulary is {} and the base's is {}: the rows are not comparable",
            limits.vocab, base.n_vocab
        ));
    }
    if base.n_ctx > limits.context_tokens {
        return Err(format!(
            "a {}-token chunk does not fit the plan's {} context",
            base.n_ctx, limits.context_tokens
        ));
    }
    let per_forward = if cli.kld_t == 0 {
        limits.chunk_tokens
    } else {
        cli.kld_t
    };
    if per_forward == 0 || per_forward > limits.chunk_tokens_max {
        return Err(format!(
            "T {per_forward} is outside the plan's 1..={} tokens per forward (the plan's \
             logits window is {}, and a chunk wider than that returns its rows in bands of it)",
            limits.chunk_tokens_max, limits.chunk_tokens
        ));
    }
    println!(
        "engine: plan chunk_tokens {} of {}  context {}  vocab {}; T {} token(s) per forward ({})",
        limits.chunk_tokens,
        limits.chunk_tokens_max,
        limits.context_tokens,
        limits.vocab,
        per_forward,
        if cli.kld_t == 0 {
            "the plan's logits window, our condition; basalt's gate is T=3 decode-path int8-KV"
        } else {
            "--kld-t"
        }
    );
    let scoring_rule = format!(
        "scoring rule: each chunk's first {} tokens are the prompt; positions {}..={} are scored \
         against the token each predicts (p + 1), which is the base's second half; T (tokens per \
         forward) {per_forward}",
        base.first_position(),
        base.first_position(),
        base.n_ctx - 2,
    );
    println!("{scoring_rule}");

    // The warm-up forwards run the measured shape, so what they warm is what the
    // scored loop uses. Their rows are discarded: KLD is deterministic, so this
    // buys wall-clock honesty and nothing else.
    let warmup_started = Instant::now();
    if cli.warmup > 0 {
        let ids = base.ids(0)?;
        let positions = base.positions();
        let mut ours = vec![0.0f32; positions.len() * limits.vocab as usize];
        for pass in 0..cli.warmup {
            reset(&mut model)?;
            let report = model
                .prefill_logits_at(&ids, &positions, &mut ours, per_forward)
                .map_err(|error| format!("warm-up forward {pass} failed: {error}"))?;
            if report.all_finite != 1 {
                return Err(format!("warm-up forward {pass} was not finite"));
            }
        }
    }
    let warmup_seconds = warmup_started.elapsed().as_secs_f64();

    let chunks = if cli.chunks == 0 {
        base.n_chunk
    } else {
        cli.chunks.min(base.n_chunk)
    };
    let rows_path = out.join("rows.tsv");
    let mut file = File::create(&rows_path)
        .map_err(|error| format!("cannot create {}: {error}", rows_path.display()))?;
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get());
    let mut scored_rows: u64 = 0;
    let mut forward_ns: u64 = 0;
    let mut cold_fetches: u64 = 0;
    let mut score_ns: u128 = 0;
    let positions = base.positions();
    let vocab = limits.vocab as usize;
    let scored_started = Instant::now();
    for chunk in 0..chunks {
        let chunk_started = Instant::now();
        let ids = base.ids(chunk)?;
        let mut ours = vec![0.0f32; positions.len() * vocab];
        reset(&mut model)?;
        let report = model
            .prefill_logits_at(&ids, &positions, &mut ours, per_forward)
            .map_err(|error| format!("chunk {chunk}'s prefill failed: {error}"))?;
        if report.all_finite != 1 {
            return Err(format!(
                "chunk {chunk}'s forward was not finite (layer mask {:#x})",
                report.layer_finite
            ));
        }
        if report.layers != LAYERS {
            return Err(format!(
                "chunk {chunk}'s forward walked {} layers, not {LAYERS}",
                report.layers
            ));
        }
        if report.sampled != positions.len() as u32 {
            return Err(format!(
                "chunk {chunk} sampled {} rows, not {}",
                report.sampled,
                positions.len()
            ));
        }
        forward_ns += report.elapsed_ns;
        cold_fetches += u64::from(report.cold_fetches);

        let block = base.chunk_rows(chunk)?;
        let score_started = Instant::now();
        let lines = score_rows(base, &block, &ids, &ours, vocab, chunk, threads)?;
        score_ns += score_started.elapsed().as_nanos();
        for text in &lines {
            writeln!(file, "{text}")
                .map_err(|error| format!("writing rows.tsv failed: {error}"))?;
        }
        scored_rows += lines.len() as u64;
        println!(
            "  chunk {}/{}: {} rows, {:.2} s (prefill {:.2} s, {} cold fetches)",
            chunk + 1,
            chunks,
            lines.len(),
            chunk_started.elapsed().as_secs_f64(),
            report.elapsed_ns as f64 / 1e9,
            report.cold_fetches,
        );
        std::io::stdout().flush().ok();
    }
    let scored_seconds = scored_started.elapsed().as_secs_f64();
    drop(file);
    if scored_rows == 0 {
        return Err("nothing was scored, so a summary would be vacuous".to_owned());
    }

    let text = std::fs::read_to_string(&rows_path)
        .map_err(|error| format!("{} does not read back: {error}", rows_path.display()))?;
    let summary = summarize(&text);
    let verdict = verdict_of(&summary)?;
    let wall = started.elapsed().as_secs_f64();
    let cost = format!(
        "wall {wall:.0} s (load {load_seconds:.0} s; warm-up {} forwards {warmup_seconds:.0} s; \
         scored {scored_seconds:.0} s at {:.2} s/chunk, of which prefill {:.0} s and KLD {:.0} s on \
         {threads} threads); {cold_fetches} cold expert fetches",
        cli.warmup,
        scored_seconds / chunks as f64,
        forward_ns as f64 / 1e9,
        score_ns as f64 / 1e9,
    );
    // The bar is a KLD mean, so that decides at-or-above. `ln(PPL/base)` is the
    // PPL column that survives a different chunk count — this slice's base PPL is
    // its own, so `PPL 2.31 against 3.29` would compare two corpora slices.
    let above = verdict.kld_mean <= BASALT_KLD_MEAN;
    let basalt_ln_ppl = (BASALT_PPL / BASALT_BASE_PPL).ln();
    let line = format!(
        "{}: KLD mean {:.5} against basalt's {BASALT_KLD_MEAN} ({:.5} {}), same top-1 {:.2}% \
         against {BASALT_SAME_TOP1}%, ln(PPL/base) {:.5} against their {basalt_ln_ppl:.5} \
         (PPL {:.4} over base {:.4}, {chunks} chunks at T {per_forward})",
        if above {
            "AT OR ABOVE THE BAR"
        } else {
            "BELOW THE BAR"
        },
        verdict.kld_mean,
        (verdict.kld_mean - BASALT_KLD_MEAN).abs(),
        if above { "inside" } else { "outside" },
        verdict.top1,
        verdict.ln_ppl,
        verdict.ppl,
        verdict.base_ppl,
    );
    let report = format!(
        "qualitygate\n{}\n{}\n{}\n{cost}\n{line}\n",
        base.describe(),
        scoring_rule,
        summary
    );
    println!("\n{summary}");
    println!(
        "KLD median {:.5}  p99 {:.4}  max {:.4}   (T {per_forward}, {chunks} chunks of {} ids, \
         {scored_rows} scored rows)",
        verdict.median, verdict.p99, verdict.max, base.n_ctx,
    );
    println!("{cost}\n{line}");
    std::fs::write(out.join("report.txt"), &report)
        .map_err(|error| format!("cannot write report.txt: {error}"))?;
    std::fs::write(out.join("verdict.txt"), format!("{line}\n"))
        .map_err(|error| format!("cannot write verdict.txt: {error}"))?;
    Ok(())
}

fn reset(model: &mut LoadedModel) -> Result<(), String> {
    model.reset().map_err(|error| {
        format!("the model did not return to its start-of-sequence state: {error}")
    })
}

/// Scores one chunk's rows, splitting them across threads.
///
/// One row is one vocabulary pass and independent of every other, so the KLD
/// (6.3e9 exponentials over the full base) does not have to be serial with the
/// GPU idle. The lines come back in row order whatever the split is.
fn score_rows(
    base: &Base,
    block: &[u8],
    ids: &[u32],
    ours: &[f32],
    vocab: usize,
    chunk: u32,
    threads: usize,
) -> Result<Vec<String>, String> {
    let rows = base.rows as usize;
    if ours.len() != rows * vocab {
        return Err(format!(
            "the engine returned {} logits for {rows} rows of {vocab}",
            ours.len()
        ));
    }
    let first = base.first_position();
    let mut lines: Vec<String> = vec![String::new(); rows];
    let failure: Mutex<Option<String>> = Mutex::new(None);
    let per = rows.div_ceil(threads.clamp(1, rows));
    std::thread::scope(|scope| {
        let mut start = 0usize;
        let mut handles = Vec::new();
        for share in lines.chunks_mut(per) {
            let end = start + share.len();
            let failure = &failure;
            handles.push(scope.spawn(move || {
                for r in start..end {
                    let scored = base.row(block, r as u32).and_then(|row| {
                        let position = first + r as u32;
                        let target = ids[(position + 1) as usize];
                        score_position(&ours[r * vocab..][..vocab], &row, target)
                    });
                    match scored {
                        Ok(scored) => {
                            let position = first + r as u32;
                            share[r - start] =
                                line(chunk, position, ids[(position + 1) as usize], &scored);
                        }
                        Err(error) => {
                            if let Ok(mut locked) = failure.lock() {
                                *locked = Some(error);
                            }
                            return;
                        }
                    }
                }
            }));
            start = end;
        }
        for handle in handles {
            handle.join().ok();
        }
    });
    if let Some(error) = failure
        .into_inner()
        .map_err(|_| "the failure slot poisoned".to_owned())?
    {
        return Err(error);
    }
    Ok(lines)
}
