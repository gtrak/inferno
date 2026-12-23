//! Configuration: a TOML file, environment overrides and the command line, in
//! that order of precedence.
//!
//! `deny_unknown_fields` is deliberate: a misspelled key would otherwise be
//! silently ignored and the server would start with a default the operator did
//! not ask for. Starting refuses instead.

use std::net::SocketAddr;
use std::path::PathBuf;

use clap::ValueEnum;
use figment::Figment;
use figment::providers::{Env, Format, Serialized, Toml};
use serde::{Deserialize, Serialize};

use crate::engine::drafter::SpeculationConfig;

/// Prefix of the environment overrides (`INFERNO_LOG__LEVEL=debug`).
///
/// The prefix is shared with the engine and the build, which read their own
/// `INFERNO_*` variables (`INFERNO_MODEL_DIR`, `INFERNO_SHARD_LOAD`,
/// `INFERNO_DENSE_FP8`, `INFERNO_DENSE_INT8`, `INFERNO_GUARD_BANDS`,
/// `INFERNO_KERNEL_AUDIT*`,
/// `INFERNO_HOT_SLABS`, the `INFERNO_CORE_STAMP`/`INFERNO_ALLOW_STALE` pair,
/// `INFERNO_LOG` as the log filter). The environment layer therefore accepts a
/// variable only when it names a key [`Config`] declares: see [`env_layer`].
const ENV_PREFIX: &str = "INFERNO_";

/// Where a configuration value came from, for the startup log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueSource {
    /// Built-in default.
    Default,
    /// The TOML file.
    File,
    /// An `INFERNO_*` variable.
    Environment,
    /// The command line.
    CommandLine,
}

/// Which engine the server drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum EngineKind {
    /// The real checkpoint over four in-process rank worker threads
    /// (`engine::LocalEngine`): the loaded-model API, layer split 14/12/10/12.
    Local,
    /// The real Zig core through the C ABI (issue I-15; the core does not
    /// export that ABI yet, so this refuses to start).
    Zig,
    /// A deterministic GPU-free engine, for tests and benchmarks.
    Mock,
}

impl std::fmt::Display for EngineKind {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Local => write!(formatter, "local"),
            Self::Zig => write!(formatter, "zig"),
            Self::Mock => write!(formatter, "mock"),
        }
    }
}

/// Log output shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum LogFormat {
    /// One JSON object per event.
    Json,
    /// Human readable lines.
    Pretty,
}

/// `[log]` section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogConfig {
    /// `tracing` filter directive, e.g. `info` or `inferno_server=debug,warn`.
    pub level: String,
    /// Output shape.
    pub format: LogFormat,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: "info".to_owned(),
            format: LogFormat::Pretty,
        }
    }
}

/// `[metrics]` section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsConfig {
    /// Exposes `/metrics` when true; returns 404 when false.
    pub enabled: bool,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self { enabled: true }
    }
}

/// The effective server configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// `host:port` to listen on.
    pub listen: String,
    /// Directory holding `tokenizer.json` and `chat_template.jinja`.
    pub model_path: PathBuf,
    /// The model id clients ask for and `/v1/models` reports.
    pub model_id: String,
    /// Admission limit; excess requests get 429.
    pub max_concurrent_requests: u32,
    /// Context window the model is served with. The plan sizes the KV and the
    /// recurrent state for it, so this is the only memory figure a deployment
    /// sets: a separate byte budget would be a second number for the same thing.
    pub max_context: u32,
    /// Which engine to drive.
    pub engine: EngineKind,
    /// Log level and format.
    pub log: LogConfig,
    /// Metric exposure.
    pub metrics: MetricsConfig,
    /// Host-RAM budget for the prefix cache's parked blocks (`PLAN` §4).
    ///
    /// **Zero — the default — is the cache switched off**, and the prompt path
    /// is then byte for byte the one before it. A deployment that turns it on
    /// also has to reserve block checkpoints in the core (`INFERNO_CHECKPOINTS`,
    /// 1..=8): the engine refuses to start with a budget and no reserve, naming
    /// the variable, because a hit would have no recurrence to restore from.
    pub cache_host_bytes: u64,
    /// Device-side budget for cache-resident blocks. Deducted from the aggregate
    /// context budget
    /// (`sum(slot_context) + cached_tokens * 7104/7620 <= aggregate_context_tokens`),
    /// which one `max_context` slot already fills: in P1 this must be 0 and a
    /// non-zero value is refused at start with that rule in the message.
    pub cache_device_bytes: u64,
    /// Tokens one cached block covers (2,048: 13.9 MiB a rank, 55.5 MiB across
    /// the four). A 1,024 block shares more finely at twice the node count.
    pub block_tokens: u32,
    /// The width every prefill ends with, and the clamp a prefix hit is taken
    /// against: the identity contract (D3, `SPEC` §12.11). `0` turns the pin off.
    pub prefill_tail_tokens: u32,
    /// Spacing of the checkpoint ladder on the shared head: a hit restores the
    /// deepest rung at or below its boundary and re-prefills from there.
    pub prefix_checkpoint_tokens: u32,
    /// Wall-clock budget of one request.
    pub request_timeout_ms: u64,
    /// How long a shutdown waits for in-flight requests before cancelling them.
    pub drain_timeout_ms: u64,
    /// The pass that warms the pools before the engine reports ready.
    pub warmup: WarmupConfig,
    /// The drafted decode loop (`[speculation]`): whether a greedy request's
    /// decode runs speculative rounds, at what depth and through which drafter.
    /// **Off by default** — the decode loop before it, byte for byte.
    ///
    /// A request whose sampling mode is not greedy (`temperature > 0`) and one
    /// whose prompt prefilled in more than one forward run unassisted: the
    /// accept rule is a greedy rule (`engine::speculate::Round`), and the draft
    /// module's KV fill reads the prompt's hidden rows, which only the last
    /// forward leaves in `state.hyper`.
    pub speculation: SpeculationConfig,
}

/// The pass that warms the pools before the engine reports ready.
///
/// The first request over a cold expert pool paid a 7.0 s TTFT against 0.69 s
/// for the same request warm, so the cost belongs at boot — where `/healthz` is
/// 503 — and not on the operator's first turn. One short prefill and a few
/// decode steps is what the local engine runs; it is a warm-up, not a request,
/// so no request counter moves for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WarmupConfig {
    /// Run the warm-up before the engine reports ready.
    pub enabled: bool,
    /// Token ids of the warm-up prompt.
    pub prompt_tokens: Vec<u32>,
    /// Decode steps after the warm-up prefill (`0` warms the prefill alone).
    pub decode_steps: u32,
}

/// The default warm-up prompt: prompt A, the published trace's first sixteen
/// ids, which is the same prompt the real-checkpoint tests decode.
const WARMUP_PROMPT_A: [u32; 16] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
];

impl Default for WarmupConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            prompt_tokens: WARMUP_PROMPT_A.to_vec(),
            decode_steps: 4,
        }
    }
}

/// The model directory the engine is built for, unless the config says otherwise.
///
/// The weights never live in the repository, so the default follows the user's
/// home directory; every deployment is expected to set `model_path` explicitly.
fn default_model_path() -> PathBuf {
    match std::env::var("HOME") {
        Ok(home) => PathBuf::from(home).join("models/qwen38-flash-next-nvfp4"),
        Err(_) => PathBuf::from("/models/qwen38-flash-next-nvfp4"),
    }
}

/// The key paths [`Config`] declares, e.g. `listen` and `log.level`, taken from
/// the type's own serialisation so the list cannot drift from the fields.
///
/// Test-only: the layer itself works from the fields' names, not from this walk,
/// so the production build has no reason to compute it.
#[cfg(test)]
fn declared_keys() -> Vec<String> {
    fn walk(value: &serde_json::Value, prefix: &str, keys: &mut Vec<String>) {
        match value {
            serde_json::Value::Object(fields) => {
                for (field, item) in fields {
                    let path = match prefix.is_empty() {
                        true => field.clone(),
                        false => format!("{prefix}.{field}"),
                    };
                    walk(item, &path, keys);
                }
            }
            _ => keys.push(prefix.to_owned()),
        }
    }

    let mut keys = Vec::new();
    let defaults = serde_json::to_value(Config::default()).expect("Config serialises");
    walk(&defaults, "", &mut keys);
    keys.sort();
    keys
}

// Every `INFERNO_*` the **Zig core** reads, generated by `host/build.rs` from
// the `getenv` calls in `core/src`, with the file that reads it.
//
// This is the half that used to be a hand-maintained mirror: a variant landing
// in `core/src` and not here was refused by the server at startup, which is a
// variant that half-lands. It cannot fall behind now, because the list *is*
// the core's source.
//
// A name spelled some other way - a `const` holding the variable's name, an
// accessor that takes one - is not found by the scan, which is why the hand
// list below is merged with it rather than replaced by it: the generated half
// can only add, never take away, so the failure mode stays loud (a key the
// core reads is accepted) instead of quiet (a key nobody reads is refused).
include!(concat!(env!("OUT_DIR"), "/core_variables.rs"));

/// The `INFERNO_*` names that belong to another reader, with the code that
/// reads each one, as (lower-case name, owner).
///
/// **Why this list has to exist.** The `INFERNO_` prefix is shared by four
/// readers: this configuration, the Zig engine, `build.rs` and `telemetry`, and
/// an operator's shell exports whichever of them the work needs
/// (`INFERNO_MODEL_DIR=... bash tools/gate.sh`). The environment layer folds
/// every `INFERNO_*` variable onto a key, and `deny_unknown_fields` then refuses
/// the ones no field names, so an exported engine variable used to abort
/// startup - and turned three `config::tests` red for a reason unrelated to what
/// the gate was checking (I-102). The tempting fix in that moment is to unset
/// the variable, which is how checkpoint coverage gets lost.
///
/// The list is exhaustive on purpose: a foreign name left out of it is a trap for
/// the next operator, and
/// `every_environment_variable_the_tree_reads_is_a_config_key_or_registered`
/// below fails when the sources read a name that is neither a configuration key
/// nor registered here. The other direction matters too: a name this list
/// absorbs that is really a typo would be accepted silently, which is why
/// `an_unknown_environment_key_is_still_refused` (server/tests/config_env.rs)
/// still has to hold.
///
/// The generated half above cannot take a name away from this one, so the
/// hand-maintained list shrinks only when a name's reader stops being spelled
/// as a bare `getenv` call in `core/src`.
const FOREIGN_VARIABLES: [(&str, &str); 74] = [
    (
        "layer_gaps",
        "core/src/hw/kernel_family.zig: the W13-GAP inter-launch gap census (default off)",
    ),
    ("alloc_debug", "core/testing_alloc.zig"),
    ("allow_stale", "host/perf/freshness.rs (I-086 escape hatch)"),
    ("bench", "core/kernels/{gemv,moe}.zig benchmark switch"),
    ("chunk_tokens", "core/weights/shard.zig (I-119 chunk arm)"),
    (
        "decode_ids",
        "host/src/bin/perfbench.rs: prints the tail rank's argmax sequence \
         (INFERNO_DECODE_IDS)",
    ),
    (
        "dense_int8",
        "core/weights/dense_int8.zig: the Q8_0 dense arm",
    ),
    (
        "dense_int8_foldfree",
        "core/weights/dense_int8.zig: the per-row scale layout, read through \
         `foldfree_variable`, and host/load/ffi.rs (`q8_scales_per_row`) for the \
         load's byte comparison (KLD arm, default off)",
    ),
    (
        "dense_mma",
        "core/kernels/gemv.zig: read through `dense_mma_variable`, so not a bare getenv",
    ),
    (
        "gemm_fixture",
        "core/src/ref/tests.zig: the off-the-shelf GEMM oracle fixture (I-138)",
    ),
    (
        "indexer_mma",
        "core/kernels/attention.zig: read through `scores_variable`, so not a bare getenv \
         (the tensor-pipe block-score arm)",
    ),
    (
        "int8_prefill",
        "core/model/exec.zig: the int8 expert prefill arm",
    ),
    (
        "hyper_hc8",
        "core/weights/hyper_hc8.zig: the hc8 hyper-mix arm (int8 codes + one \
         fp16 scale per 32, default off)",
    ),
    (
        "hyper_hc8_draft",
        "core/weights/hyper_hc8.zig: whether the draft (MTP) module's three \
         mixers join the hc8 claim (default on; `0` is the target-only arm)",
    ),
    (
        "hyper_single",
        "core/kernels/elementwise.zig: the one-term M=32 hyper-connection block \
         (shipped default since ef5e0e2, read through `hyper_mma_single_variable`)",
    ),
    (
        "hyper_layout",
        "core/kernels/elementwise.zig: the one-term block on its conflict-free \
         layout (default off, read through `hyper_mma_layout_variable`)",
    ),
    (
        "hyper_read_fused",
        "core/kernels/elementwise.zig: the one-term block with its scale pass \
         folded into the `down` staging loop (read through \
         `hyper_mma_read_fused_variable`)",
    ),
    (
        "expert_mma",
        "core/model/exec.zig: the prefill ladder's selector (gemv|bf16|q8|fp4)",
    ),
    (
        "expert_fuse",
        "core/model/exec.zig: the fused gate/up and down/scatter form (0 = the A/B arm)",
    ),
    ("context_tokens", "host/tests/real_pool_split.rs input"),
    (
        "fetch_transport",
        "core/model/multi.zig: copy engine vs SM kernel",
    ),
    (
        "gpu_locked",
        "host/src/bin/qualitygate.rs: the legacy lock marker",
    ),
    (
        "dequant_prefill",
        "core/model/exec.zig (I-123 prefill arithmetic)",
    ),
    ("core_stamp", "host/build.rs (I-086 stamp)"),
    (
        "dense_f32x_hmma",
        "core/model/exec.zig (I-135 f32-activation tensor-core arm)",
    ),
    (
        "dense_fp8",
        "core/weights/dense_fp8.zig (I-071 dtype switch)",
    ),
    (
        "dense_hmma",
        "core/model/exec.zig (I-133 dense prefill tensor-core arm)",
    ),
    (
        "dense_int8_mma",
        "core/model/exec.zig (I-147 int8 dense tensor-core arm)",
    ),
    (
        "dense_int8_mma_staged",
        "core/model/exec.zig (I-147b staged Q8_1 plane arm)",
    ),
    ("fetch_audit", "core/model/multi.zig"),
    (
        "moe_act_dump",
        "core/model/exec.zig: where the two-term FP4 gate's real activation \
         capture is written",
    ),
    (
        "moe_act_fixture",
        "core/kernels/moe.zig: the two-term FP4 gate reads that capture back",
    ),
    ("grouped_prefill", "core/model/exec.zig"),
    ("guard_bands", "core/hw/buffer.zig, model/exec.zig (I-033)"),
    ("head_gather_audit", "core/model/loaded.zig (I-106)"),
    (
        "hyper_gemm",
        "core/model/exec.zig (the hyper-connection GEMM form: mma | gemm | tiled)",
    ),
    (
        "hyper_tile",
        "core/kernels/elementwise.zig (I-131 hyper tiling arm)",
    ),
    (
        "hop_depth",
        "core/weights/shard.zig: the layer split's hop ring arm",
    ),
    (
        "split_ranges",
        "core/mem/placement.zig: the layer split's range table (balanced|even)",
    ),
    ("hot_slabs", "core/mem/placement.zig, weights/shard.zig"),
    (
        "hot_policy",
        "core/weights/shard.zig: even (the walk's order) or demand (the measured \
         route mass), the residency map's policy",
    ),
    (
        "route_profile",
        "core/mem/route_profile.zig: where a rank writes its per-(layer, expert) \
         route mass, and where the planner reads one back",
    ),
    (
        "evict_policy",
        "core/model/multi.zig: the fetch pool's victim rule, recency or mass",
    ),
    ("kernel_audit", "core/hw/kernel_audit.zig"),
    ("kernel_audit_host", "core/hw/kernel_audit.zig"),
    ("kernel_audit_order", "core/hw/kernel_audit.zig"),
    ("kernel_audit_skip", "core/hw/kernel_audit.zig"),
    ("kernel_audit_stride", "core/hw/kernel_audit.zig"),
    ("kernel_audit_tokens", "core/hw/kernel_audit.zig"),
    ("live_device", "host/perf/efficiency.rs"),
    ("live_reads", "host/perf/efficiency.rs"),
    (
        "log",
        "host/telemetry.rs log filter (the documented INFERNO_LOG)",
    ),
    ("long_context", "host/tests/real_quality.rs input"),
    (
        "micro_batch",
        "core/weights/shard.zig: the micro-batched forward arena arm",
    ),
    (
        "model_dir",
        "core/weights/*, host/load/*: the checkpoint directory",
    ),
    ("natural_chunk", "host/tests/real_quality.rs input"),
    (
        "pinned_slabs",
        "core/model/multi.zig: the pinned cold cache's slot count",
    ),
    ("pool_slabs", "host/tests/real_pool_split.rs input"),
    ("pool_window", "core/model/multi.zig"),
    ("prefill_union", "core/model/exec.zig"),
    (
        "prefetch_ring",
        "core/model/multi.zig: the expert-blob prefetch ring's depth \
         (`INFERNO_PREFETCH_RING`); the variable is read as a bare `getenv` \
         literal, but its name is also printed on a non-comment line when the \
         depth is refused, which is the mention this registry exists to answer",
    ),
    ("probe_repeats", "core/bench/main.zig"),
    (
        "q8_rows_mma",
        "core/kernels/gemv.zig: the small-N int8 dense tile for the verify's \
         2..9 rows (read through `q8_rows_mma_variable`, default OFF - its \
         activation is Q8_1-quantised, so it is an arithmetic arm; W20-MMATILE \
         measured it at 0.36-0.79x of the FFMA rows forms and nothing \
         dispatches to it by default)",
    ),
    (
        "q8_scales_f16",
        "core/weights/dense_int8.zig: the Q8_0 scale-width arm (f32 -> f16, \
         default ON since W13-STACK's B-RN fix; `0`/`off`/`false` selects the \
         f32 layout, empty/absent/any other value the f16 one)",
    ),
    ("quality_trace", "host/tests/real_quality.rs input"),
    ("route_audit", "core/model/exec.zig"),
    (
        "route_speculative",
        "core/model/{exec,loaded}.zig: the no-sync device route (W13-A2; default \
         ON warm-only since W19-A2WARM, absent = ON and `0`/`off`/`false` = the \
         A1 per-layer status readback path)",
    ),
    ("route_stats", "core/model/{exec,loaded}.zig"),
    (
        "shard_load",
        "core/weights/shard.zig, host/load/*: the opt-in load",
    ),
    (
        "mtp_draft",
        "host/src/engine/drafter.rs: the depth the drafter portfolio's MTP \\
         fallback proposes (`INFERNO_MTP_DRAFT`, default `INFERNO_MTP_K`, W9-SUFFIX2)",
    ),
    (
        "suffix_draft",
        "host/src/engine/drafter.rs: the suffix/n-gram drafter's draft depth \\
         (`INFERNO_SUFFIX_DRAFT`, default 0 = off, W9-SUFFIX)",
    ),
    (
        "suffix_min_match",
        "host/src/engine/drafter.rs: the shortest suffix match that earns a \\
         proposal (`INFERNO_SUFFIX_MIN_MATCH`, default 3, W9-SUFFIX)",
    ),
    (
        "sampled_spec",
        "host/src/engine/local.rs: the sampled drafted loop's switch \\
         (`INFERNO_SAMPLED_SPEC`, default on; absent/empty = on and `0`/`off` = \\
         off; a narrow sampled request may use the drafted loop, W20-SAMP/W21-DEFAULTS)",
    ),
    ("tp4", "host/tests/real_decode.rs input"),
];

/// The `INFERNO_*` environment layer: `INFERNO_A__B` maps onto the `a.b` key,
/// and the names in [`FOREIGN_VARIABLES`] are dropped rather than folded.
///
/// `ignore` runs after `split`, so the comparison is on the mapped key path
/// (`INFERNO_LOG__LEVEL` is `log.level`, `INFERNO_MODEL_DIR` is `model_dir`),
/// which is why only the bare foreign names are listed. Nested keys under a
/// foreign name (`INFERNO_MODEL_DIR__X`) are not documented, are nobody's, and
/// still refuse as unknown fields.
fn foreign_variables() -> Vec<&'static str> {
    // The core's list first: it is the one that cannot go stale, and it is what
    // makes a kernel-variant switch a single landing instead of two files.
    let mut foreign: Vec<&'static str> = CORE_VARIABLES.iter().map(|(name, _)| *name).collect();
    foreign.extend(FOREIGN_VARIABLES.iter().map(|(name, _)| *name));
    foreign
}

fn env_layer() -> Env {
    let foreign = foreign_variables();
    Env::prefixed(ENV_PREFIX).split("__").ignore(&foreign)
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8080".to_owned(),
            model_path: default_model_path(),
            model_id: "qwen3.8-flash-next-nvfp4".to_owned(),
            max_concurrent_requests: 8,
            max_context: 32768,
            cache_host_bytes: 0,
            cache_device_bytes: 0,
            block_tokens: 2_048,
            prefill_tail_tokens: 2_048,
            prefix_checkpoint_tokens: 8_192,
            engine: EngineKind::Local,
            log: LogConfig::default(),
            metrics: MetricsConfig::default(),
            request_timeout_ms: 120_000,
            drain_timeout_ms: 10_000,
            warmup: WarmupConfig::default(),
            speculation: SpeculationConfig::default(),
        }
    }
}

/// Command-line overrides, all optional so the layers below win when absent.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Overrides {
    /// `--listen`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub listen: Option<String>,
    /// `--model-path`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_path: Option<PathBuf>,
    /// `--model-id`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// `--max-concurrent-requests`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_concurrent_requests: Option<u32>,
    /// `--max-context`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_context: Option<u32>,
    /// `--engine`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineKind>,
    /// `--log-level`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_level: Option<String>,
    /// `--log-format`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_format: Option<LogFormat>,
    /// `--request-timeout-ms`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_timeout_ms: Option<u64>,
    /// `--drain-timeout-ms`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drain_timeout_ms: Option<u64>,
    /// `--no-metrics`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<MetricsConfig>,
}

impl Overrides {
    /// Folds the CLI into the `Config` shape figment merges.
    fn into_layer(self) -> OverridesLayer {
        OverridesLayer {
            listen: self.listen,
            model_path: self.model_path,
            model_id: self.model_id,
            max_concurrent_requests: self.max_concurrent_requests,
            max_context: self.max_context,
            engine: self.engine,
            log: if self.log_level.is_some() || self.log_format.is_some() {
                Some(PartialLogConfig {
                    level: self.log_level,
                    format: self.log_format,
                })
            } else {
                None
            },
            metrics: self.metrics,
            request_timeout_ms: self.request_timeout_ms,
            drain_timeout_ms: self.drain_timeout_ms,
        }
    }
}

/// The CLI layer in the shape of [`Config`], with nested sections as partials.
#[derive(Debug, Clone, Serialize)]
struct OverridesLayer {
    #[serde(skip_serializing_if = "Option::is_none")]
    listen: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_concurrent_requests: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_context: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    engine: Option<EngineKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    log: Option<PartialLogConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<MetricsConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_timeout_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    drain_timeout_ms: Option<u64>,
}

/// `[log]` with optional members, so a CLI override keeps the file's other half.
#[derive(Debug, Clone, Serialize)]
struct PartialLogConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    level: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<LogFormat>,
}

/// A configuration that cannot be served.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// A layer could not be read or does not fit `Config` (unknown key, wrong type).
    #[error("configuration is invalid: {0}")]
    Layered(#[from] Box<figment::Error>),
    /// A value is well typed but not usable.
    #[error("configuration is invalid: {0}")]
    Invalid(String),
}

impl Config {
    /// Builds the effective configuration: defaults, then the TOML file, then the
    /// environment, then the command line.
    pub fn load(
        path: Option<&std::path::Path>,
        overrides: Overrides,
    ) -> Result<(Self, ConfigSources), ConfigError> {
        let mut figment = Figment::from(Serialized::defaults(Config::default()));
        let mut sources = ConfigSources::default();
        if let Some(path) = path {
            figment = figment.merge(Toml::file(path));
            sources.file = Some(path.display().to_string());
        }
        let environment = env_layer();
        // Asked of the layer itself rather than of `std::env::vars`, so "the
        // environment contributed" means a declared key is set: an exported
        // `INFERNO_MODEL_DIR` is the engine's, not this configuration's.
        sources.environment = environment.iter().next().is_some();
        figment = figment.merge(environment);
        let overrides = overrides.into_layer();
        sources.command_line = overrides.has_values();
        figment = figment.merge(Serialized::defaults(overrides));

        let config: Self = figment
            .extract()
            .map_err(|error| ConfigError::Layered(Box::new(error)))?;
        config.validate()?;
        Ok((config, sources))
    }

    /// Rejects values that are well typed but unusable.
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.socket_address()
            .map_err(|error| ConfigError::Invalid(format!("listen: {error}")))?;
        if self.max_concurrent_requests < 1 {
            return Err(ConfigError::Invalid(
                "max_concurrent_requests must be at least 1".to_owned(),
            ));
        }
        if self.max_context < 2 {
            return Err(ConfigError::Invalid(
                "max_context must leave room for a prompt and a token".to_owned(),
            ));
        }
        if self.request_timeout_ms < 1 {
            return Err(ConfigError::Invalid(
                "request_timeout_ms must be at least 1".to_owned(),
            ));
        }
        if self.block_tokens < 1 {
            return Err(ConfigError::Invalid(
                "block_tokens must be at least 1".to_owned(),
            ));
        }
        // A rung sits on a block boundary: the import below a restore point is
        // whole blocks, and a rung inside a block would leave the re-prefill
        // starting mid-block.
        if self.prefix_checkpoint_tokens == 0
            || !self
                .prefix_checkpoint_tokens
                .is_multiple_of(self.block_tokens)
        {
            return Err(ConfigError::Invalid(format!(
                "prefix_checkpoint_tokens {} must be a positive multiple of block_tokens {}",
                self.prefix_checkpoint_tokens, self.block_tokens
            )));
        }
        // The tail is a chunk of a prompt: wider than the whole context it could
        // never be one. Only a deployment with the cache on can meet it, so a
        // cache-off configuration's tail is left alone (it is unused).
        if self.cache_host_bytes > 0 && self.prefill_tail_tokens > self.max_context {
            return Err(ConfigError::Invalid(format!(
                "prefill_tail_tokens {} is wider than the {} token context",
                self.prefill_tail_tokens, self.max_context
            )));
        }
        if self.warmup.enabled {
            if self.warmup.prompt_tokens.is_empty() {
                return Err(ConfigError::Invalid(
                    "warmup.prompt_tokens must hold at least one token while warmup.enabled is \
                     true (set warmup.enabled = false to skip the warm-up)"
                        .to_owned(),
                ));
            }
            // One sequence: the prompt's rows, then one row per decode step.
            let rows = self.warmup.prompt_tokens.len() as u64 + u64::from(self.warmup.decode_steps);
            if rows > u64::from(self.max_context) {
                return Err(ConfigError::Invalid(format!(
                    "warmup uses {rows} rows of the {} token context",
                    self.max_context
                )));
            }
        }
        if self.model_id.trim().is_empty() {
            return Err(ConfigError::Invalid(
                "model_id must not be empty".to_owned(),
            ));
        }
        self.speculation
            .validate()
            .map_err(|error| ConfigError::Invalid(format!("speculation: {error}")))?;
        tracing_subscriber::EnvFilter::try_new(&self.log.level)
            .map_err(|error| ConfigError::Invalid(format!("log.level: {error}")))?;
        Ok(())
    }

    /// The parsed `listen` address.
    pub fn socket_address(&self) -> Result<SocketAddr, std::net::AddrParseError> {
        self.listen.parse()
    }

    /// The effective configuration with secrets redacted, for the startup log.
    ///
    /// No field is a secret today; the walk is here so that adding one (an API
    /// token, a hub credential) cannot leak it into a log line by accident.
    pub fn redacted(&self) -> serde_json::Value {
        let mut value = serde_json::to_value(self).expect("Config serialises");
        redact(&mut value);
        value
    }
}

/// Masks every value whose key looks like a credential.
///
/// A key ending in `tokens` is a count or a list of token ids, never a
/// credential (`max_tokens`, `prompt_tokens`): redacting those would hide a
/// real configuration value behind `<redacted>` in `--print-config` and make an
/// operator look for a secret that is not there. Every actual credential name in
/// the tree (`api_token`, `auth_token`, `hub_secret`, …) is singular.
fn redact(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(object) => {
            for (key, item) in object.iter_mut() {
                let lowered = key.to_ascii_lowercase();
                let looks_like_a_credential = (lowered.contains("token")
                    && !lowered.ends_with("tokens"))
                    || lowered.contains("secret")
                    || lowered.contains("password")
                    || lowered.contains("credential");
                if looks_like_a_credential {
                    *item = serde_json::Value::String("<redacted>".to_owned());
                } else {
                    redact(item);
                }
            }
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(redact),
        _ => {}
    }
}

/// Where the effective configuration came from.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConfigSources {
    /// The TOML file, when one was given.
    pub file: Option<String>,
    /// True when at least one `INFERNO_*` variable is set.
    pub environment: bool,
    /// True when the command line contributed a value.
    pub command_line: bool,
}

impl OverridesLayer {
    /// True when any override is present.
    fn has_values(&self) -> bool {
        self.listen.is_some()
            || self.model_path.is_some()
            || self.model_id.is_some()
            || self.max_concurrent_requests.is_some()
            || self.max_context.is_some()
            || self.engine.is_some()
            || self.log.is_some()
            || self.metrics.is_some()
            || self.request_timeout_ms.is_some()
            || self.drain_timeout_ms.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn write_temp(name: &str, contents: &str) -> PathBuf {
        let directory = std::env::temp_dir().join(format!("inferno-config-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("temp dir");
        let path = directory.join(name);
        std::fs::write(&path, contents).expect("temp file");
        path
    }

    #[test]
    fn defaults_are_valid() {
        Config::default()
            .validate()
            .expect("the defaults are servable");
    }

    #[test]
    fn a_file_value_wins_over_the_default() {
        let path = write_temp("listen.toml", "listen = \"0.0.0.0:9001\"\n");
        let (config, sources) = Config::load(Some(&path), Overrides::default()).expect("loads");
        assert_eq!(config.listen, "0.0.0.0:9001");
        assert!(sources.file.is_some());
    }

    #[test]
    fn a_command_line_value_wins_over_the_file() {
        let path = write_temp("both.toml", "listen = \"0.0.0.0:9001\"\n");
        let overrides = Overrides {
            listen: Some("127.0.0.1:9100".to_owned()),
            ..Overrides::default()
        };
        let (config, sources) = Config::load(Some(&path), overrides).expect("loads");
        assert_eq!(config.listen, "127.0.0.1:9100");
        assert!(sources.command_line);
    }

    #[test]
    fn a_command_line_log_level_keeps_the_file_format() {
        let path = write_temp("log.toml", "[log]\nlevel = \"warn\"\nformat = \"json\"\n");
        let overrides = Overrides {
            log_level: Some("debug".to_owned()),
            ..Overrides::default()
        };
        let (config, _) = Config::load(Some(&path), overrides).expect("loads");
        assert_eq!(config.log.level, "debug");
        assert_eq!(config.log.format, LogFormat::Json);
    }

    /// **The registry is the whole namespace.**
    ///
    /// Scans the three crates' sources (not the docs and not the tests: a doc
    /// example or a test's own input is not a variable `Config` meets at
    /// startup) for every `INFERNO_*` name, and fails for one that is neither a
    /// configuration key nor registered in `FOREIGN_VARIABLES`. This is the
    /// recurrence guard for I-102: a lane that adds an engine variable meets a
    /// failure that names it and the table to register it in, instead of three
    /// unrelated `config::tests` going red the next time an operator exports it.
    #[test]
    fn every_environment_variable_the_tree_reads_is_a_config_key_or_registered() {
        const SOURCES: [&str; 3] = ["host/src", "server/src", "core/src"];
        const PREFIX: &str = "INFERNO_";

        fn sources_in(directory: &Path, found: &mut Vec<PathBuf>) {
            let Ok(entries) = std::fs::read_dir(directory) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    sources_in(&path, found);
                } else if matches!(
                    path.extension().and_then(|extension| extension.to_str()),
                    Some("rs" | "zig")
                ) {
                    found.push(path);
                }
            }
        }

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("host is a workspace member")
            .to_path_buf();
        let declared: Vec<String> = declared_keys()
            .iter()
            .map(|key| key.to_ascii_uppercase().replace('.', "__"))
            .collect();
        let mut files = Vec::new();
        for directory in SOURCES {
            sources_in(&root.join(directory), &mut files);
        }
        assert!(files.len() > 100, "the scan found {} sources", files.len());
        let mut unregistered = Vec::new();
        for path in files {
            let text = std::fs::read_to_string(&path).expect("a source file reads");
            for (number, line) in text.lines().enumerate() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                let mut rest = line;
                while let Some(index) = rest.find(PREFIX) {
                    let tail = &rest[index + PREFIX.len()..];
                    rest = tail;
                    let name: String = tail
                        .chars()
                        .take_while(|character| {
                            character.is_ascii_uppercase()
                                || character.is_ascii_digit()
                                || *character == '_'
                        })
                        .collect();
                    let name = name.trim_end_matches('_').to_owned();
                    if name.is_empty() {
                        continue;
                    }
                    let known = declared.contains(&name)
                        || FOREIGN_VARIABLES
                            .iter()
                            .any(|(foreign, _)| foreign.to_ascii_uppercase() == name)
                        // **The core's own list counts**, and it has to: it is
                        // *derived* from `core/src`'s `getenv` calls
                        // (`host/build.rs`), so a variable the engine reads is
                        // ignored by the server without an edit here. Leaving it
                        // out of this union made the guard demand a
                        // `FOREIGN_VARIABLES` entry for every core variable - the
                        // hand-mirror commit `867dc4c` removed - and went red on
                        // `INFERNO_EXPERT_STREAM`, which the core reads and the
                        // derived list already carries.
                        || CORE_VARIABLES
                            .iter()
                            .any(|(core, _)| core.to_ascii_uppercase() == name);
                    if !known {
                        unregistered.push(format!(
                            "{}:{}: {PREFIX}{name}",
                            path.strip_prefix(&root).unwrap_or(&path).display(),
                            number + 1
                        ));
                    }
                }
            }
        }
        assert!(
            unregistered.is_empty(),
            "these variables are read by the tree but are neither a `Config` key nor registered \
             in `FOREIGN_VARIABLES`, so an operator who exports one aborts startup for a reason \
             unrelated to the configuration (I-102): {unregistered:#?}"
        );
    }

    /// Every key path an `INFERNO_*` variable can set, and nothing else.
    ///
    /// Both directions are a defect: a `Config` field missing here is a
    /// variable the operator exports and the server silently ignores, and an
    /// entry here that no field declares is a key `deny_unknown_fields` then
    /// refuses - which is the trap I-102 found.
    /// The core's variables are **derived**, not mirrored: a variant that lands
    /// in `core/src` is in the server's ignore list without an edit here.
    ///
    /// The test is the property that matters - a name the scan found is a name
    /// the environment layer accepts - over the whole generated list, plus a
    /// named witness that the scan reads the right call: `dense_hmma` is a
    /// kernel-variant switch `core/model/exec.zig` reads with `getenv`, and it
    /// was a hand-maintained entry before this.
    #[test]
    fn the_core_s_variables_are_derived_from_the_core_s_source() {
        assert!(
            CORE_VARIABLES.len() > 8,
            "the scan found {} variables, which is fewer than the core reads",
            CORE_VARIABLES.len()
        );
        assert!(
            CORE_VARIABLES
                .iter()
                .any(|(name, owner)| *name == "dense_hmma" && owner.contains("exec.zig")),
            "the scan does not name the dense tensor-core arm or the file that reads it"
        );
        let ignored = foreign_variables();
        for (name, owner) in CORE_VARIABLES.iter() {
            assert!(
                ignored.contains(name),
                "INFERNO_{} is read by {owner} but the environment layer would refuse it",
                name.to_ascii_uppercase()
            );
        }
    }

    #[test]
    fn the_environment_layer_accepts_exactly_the_keys_config_declares() {
        assert_eq!(
            vec![
                "block_tokens",
                "cache_device_bytes",
                "cache_host_bytes",
                "drain_timeout_ms",
                "engine",
                "listen",
                "log.format",
                "log.level",
                "max_concurrent_requests",
                "max_context",
                "metrics.enabled",
                "model_id",
                "model_path",
                "prefill_tail_tokens",
                "prefix_checkpoint_tokens",
                "request_timeout_ms",
                "speculation.adaptive",
                "speculation.drafter",
                "speculation.enabled",
                "speculation.k",
                "speculation.suffix_depth",
                "speculation.suffix_min_match",
                "warmup.decode_steps",
                "warmup.enabled",
                "warmup.prompt_tokens",
            ],
            declared_keys(),
        );
    }

    /// The other half of the allowlist: a declared key still wins, and a
    /// non-declared one changes nothing.
    ///
    /// Driven with variables exported by
    /// `a_realistic_exported_environment_leaves_the_layering_tests_green`; run
    /// on its own it asserts the default survives, which is the same statement
    /// in the world where nothing is exported. Either way the assertion is
    /// live - there is no branch here that compares nothing.
    #[test]
    fn a_declared_key_in_the_environment_wins_over_the_default() {
        let named = std::env::var("INFERNO_MODEL_ID").ok();
        let (config, sources) = Config::load(None, Overrides::default()).expect("loads");
        let expected = named.clone().unwrap_or_else(|| Config::default().model_id);
        assert_eq!(
            expected, config.model_id,
            "INFERNO_MODEL_ID is a declared key, so it must reach `model_id` (exported: {named:?})"
        );
        if named.is_some() {
            assert!(
                sources.environment,
                "an exported declared key must be reported as an environment source"
            );
        }
    }

    /// **The trap I-102 found, run for real.**
    ///
    /// Every lane's shell exports `INFERNO_MODEL_DIR`, `INFERNO_SHARD_LOAD`,
    /// `INFERNO_DENSE_FP8` and `INFERNO_KERNEL_AUDIT*` to run the
    /// real-checkpoint tests. Those are the *engine's* variables, and the
    /// environment layer used to fold them onto `model_dir`, `shard_load`, ...
    /// where `deny_unknown_fields` refused them, so three layering tests went
    /// red for a reason unrelated to what the gate was checking - and the
    /// tempting fix was to unset the variable and lose checkpoint coverage with
    /// it.
    ///
    /// The variables are exported to a **child** process rather than set here:
    /// this binary's other tests read the environment through `Config::load` on
    /// their own threads, so a `set_var` from this one would race them.
    #[test]
    fn a_realistic_exported_environment_leaves_the_layering_tests_green() {
        // The three tests that went red, by the names the suite runs them under.
        const DRIVEN: [&str; 3] = [
            "config::tests::a_file_value_wins_over_the_default",
            "config::tests::a_command_line_value_wins_over_the_file",
            "config::tests::a_command_line_log_level_keeps_the_file_format",
        ];
        // What a lane exports to run the real-checkpoint tests on this box,
        // plus the tuning and audit switches the engine reads from the same
        // prefix. None of these but the last is a configuration key.
        let model_directory = std::env::temp_dir().join("qwen38-flash-next-nvfp4");
        let model_directory = model_directory.to_string_lossy().into_owned();
        let ambient: Vec<(&str, &str)> = vec![
            ("INFERNO_MODEL_DIR", model_directory.as_str()),
            ("INFERNO_SHARD_LOAD", "1"),
            ("INFERNO_DENSE_FP8", "1"),
            ("INFERNO_KERNEL_AUDIT", "1"),
            ("INFERNO_KERNEL_AUDIT_SKIP", "1"),
            ("INFERNO_KERNEL_AUDIT_TOKENS", "8"),
            ("INFERNO_KERNEL_AUDIT_STRIDE", "1"),
            ("INFERNO_KERNEL_AUDIT_HOST", "1"),
            ("INFERNO_KERNEL_AUDIT_ORDER", "row"),
            ("INFERNO_GUARD_BANDS", "1"),
            ("INFERNO_HOT_SLABS", "12"),
            ("INFERNO_GROUPED_PREFILL", "1"),
            ("INFERNO_CHUNK_TOKENS", "1024"),
            ("INFERNO_LOG", "inferno_host=debug"),
            ("INFERNO_MODEL_ID", "probe-from-the-environment"),
        ];
        let executable = std::env::current_exe().expect("the test binary names itself");
        let mut ran = 0usize;
        for name in DRIVEN
            .iter()
            .copied()
            .chain(["config::tests::a_declared_key_in_the_environment_wins_over_the_default"])
        {
            let mut command = std::process::Command::new(&executable);
            command.args(["--exact", "--test-threads", "1", name]);
            for (variable, value) in &ambient {
                command.env(variable, value);
            }
            let output = command
                .output()
                .unwrap_or_else(|error| panic!("the child test binary runs: {error}"));
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "{name} went red with the realistic ambient environment exported:\n\
                 {stdout}\n{stderr}"
            );
            assert!(
                stdout.contains("1 passed"),
                "{name} was selected by `--exact` but the child ran no test, so its green says \
                 nothing:\n{stdout}\n{stderr}"
            );
            ran += 1;
        }
        assert_eq!(DRIVEN.len() + 1, ran);
    }

    #[test]
    fn an_unknown_key_is_refused() {
        let path = write_temp("typo.toml", "lstien = \"0.0.0.0:9001\"\n");
        let error = Config::load(Some(&path), Overrides::default())
            .expect_err("a misspelled key must refuse to start");
        let message = error.to_string();
        assert!(message.contains("lstien"), "unexpected error: {message}");
    }

    #[test]
    fn an_unusable_value_is_refused() {
        let path = write_temp("zero.toml", "max_concurrent_requests = 0\n");
        let error = Config::load(Some(&path), Overrides::default())
            .expect_err("zero concurrency is not servable");
        assert!(error.to_string().contains("max_concurrent_requests"));
    }

    /// `[warmup]` is a normal section, and a warm-up that cannot run is refused
    /// rather than silently skipped: the engine would otherwise fail at boot
    /// with a less specific message.
    #[test]
    fn the_warmup_section_is_configurable_and_one_that_cannot_fit_is_refused() {
        let path = write_temp(
            "warmup.toml",
            "[warmup]\nenabled = false\ndecode_steps = 2\n",
        );
        let (config, sources) = Config::load(Some(&path), Overrides::default()).expect("loads");
        assert!(sources.file.is_some());
        assert!(!config.warmup.enabled);
        assert_eq!(config.warmup.decode_steps, 2);
        assert_eq!(
            config.warmup.prompt_tokens.len(),
            16,
            "the default prompt survives a section that does not name one"
        );

        // Enabled with an empty prompt is an error, not a silent skip.
        let path = write_temp(
            "warmup-empty.toml",
            "[warmup]\nenabled = true\nprompt_tokens = []\n",
        );
        let error = Config::load(Some(&path), Overrides::default())
            .expect_err("an enabled warm-up with no prompt cannot run");
        assert!(
            error.to_string().contains("warmup.prompt_tokens"),
            "the refusal must name the key: {error}"
        );

        // A warm-up longer than the context cannot fit one sequence.
        let path = write_temp("warmup-long.toml", "max_context = 8\n");
        let error = Config::load(Some(&path), Overrides::default())
            .expect_err("17 rows do not fit an 8-token context");
        assert!(error.to_string().contains("warmup uses"), "{error}");

        // With the warm-up off, the same context is servable.
        let path = write_temp(
            "warmup-off.toml",
            "max_context = 8\n[warmup]\nenabled = false\n",
        );
        Config::load(Some(&path), Overrides::default())
            .expect("a short context serves with the warm-up off");
    }

    #[test]
    fn secrets_do_not_survive_redaction() {
        let mut value = serde_json::json!({
            "model_id": "qwen",
            "api_token": "s3cret",
            "nested": {"hub_secret": "s3cret"},
            // A token *count* and a list of token ids are configuration values,
            // not secrets: `--print-config` must print them.
            "max_tokens": 64,
            "warmup": {"prompt_tokens": [248045, 8678]},
        });
        redact(&mut value);
        assert_eq!(value["model_id"], "qwen");
        assert_eq!(value["api_token"], "<redacted>");
        assert_eq!(value["nested"]["hub_secret"], "<redacted>");
        assert_eq!(value["max_tokens"], 64);
        assert_eq!(
            value["warmup"]["prompt_tokens"],
            serde_json::json!([248045, 8678])
        );
    }
}
