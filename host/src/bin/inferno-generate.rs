//! `inferno-generate`: a prompt, a token budget, and the loaded checkpoint's
//! own sampled continuation.
//!
//! This is the first executable that feeds the model's output back into the
//! model. It opens the real checkpoint across the four ranks the loader plans
//! for, opens one sequence on one rank (replica dense placement, so that rank's
//! hidden stream is complete), and runs `engine::generate::Generator` until EOS,
//! a stop string, the token budget or the context ends the text. It prints the
//! ids and the detokenized text, and names the stop reason.
//!
//! **It is a real-checkpoint command, so it is gated like the real tests.** Both
//! `INFERNO_MODEL_DIR` (a directory with `model.safetensors.index.json`) and
//! `INFERNO_SHARD_LOAD=1` must be set; otherwise it refuses before opening a
//! device. Running it maps 132 GB and copies each rank's arena, which is the
//! same cost `host/tests/real_decode.rs` documents.
//!
//! The prompt is rendered through `chat_template.jinja` as one user message by
//! default; `--raw` encodes the prompt text verbatim, which is what reproduces
//! a published trace fragment.
//!
//! ```text
//! INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 INFERNO_SHARD_LOAD=1 \
//!     cargo run --release -p inferno-host --bin inferno-generate -- \
//!     --raw --max-tokens 16 "Once upon a time"
//! ```

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use inferno_host::engine::generate::{GenerateConfig, Generator, StopReason};
use inferno_host::load::pipeline::{LoadOptions, LoadReport, checkpoint_directory, load_with};
use inferno_host::load::{DeviceSession, LoadedModel, Session};
use inferno_host::sampling::Mode;
use inferno_host::template::{ChatTemplate, RenderContext};
use inferno_host::tokenizer::Tokenizer;

/// The command line.
#[derive(Debug, Parser)]
#[command(
    name = "inferno-generate",
    about = "Generate tokens from the real checkpoint (INFERNO_SHARD_LOAD=1)"
)]
struct Cli {
    /// Prompt text.
    prompt: String,
    /// Hard ceiling on generated ids.
    #[arg(long, default_value_t = 32, value_name = "N")]
    max_tokens: u32,
    /// Sampling temperature; 0 is greedy (the default).
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    /// Nucleus threshold; used when temperature > 0 and top-k is 0.
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    /// Keep only the k highest logits; 0 disables it.
    #[arg(long, default_value_t = 0)]
    top_k: u32,
    /// Sampler seed (ignored by greedy).
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Stop string; repeat the flag to add more.
    #[arg(long = "stop", value_name = "TEXT")]
    stop: Vec<String>,
    /// Context in tokens the load plans for.
    #[arg(long, default_value_t = 4096, value_name = "N")]
    context: u32,
    /// Rank to generate on (rank r drives device r).
    #[arg(long, default_value_t = 0)]
    rank: u32,
    /// Encode the prompt verbatim instead of rendering it as one chat message.
    #[arg(long)]
    raw: bool,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("inferno-generate: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let Some(directory) = checkpoint_directory() else {
        return Err("INFERNO_MODEL_DIR must name a checkpoint directory with \
             model.safetensors.index.json"
            .into());
    };
    if std::env::var("INFERNO_SHARD_LOAD").as_deref() != Ok("1") {
        return Err(
            "set INFERNO_SHARD_LOAD=1 to copy the ~132 GB checkpoint across four ranks".into(),
        );
    }
    if cli.max_tokens == 0 {
        return Err("--max-tokens must be at least 1".into());
    }

    let mode = mode_from_flags(cli.temperature, cli.top_p, cli.top_k);
    eprintln!("sampling mode: {mode:?}, seed {}", cli.seed);
    let tokenizer = Tokenizer::from_model_directory(&directory)?;
    let prompt_text = prompt_text(&directory, &cli)?;
    let prompt_ids = tokenizer.encode(&prompt_text)?;
    if prompt_ids.is_empty() {
        return Err("the prompt tokenized to zero ids; a sequence needs at least one".into());
    }
    eprintln!(
        "prompt: {} ids, context {} tokens, max_tokens {}",
        prompt_ids.len(),
        cli.context,
        cli.max_tokens
    );
    let config = GenerateConfig {
        mode,
        seed: cli.seed,
        max_tokens: cli.max_tokens,
        stop_strings: cli.stop,
        eos_token_id: tokenizer.eos_token_id(),
    };
    // Refuse a bad sampling policy before the ~132 GB load, not after it.
    config.validate()?;

    let loaded_at = Instant::now();
    let mut plan = Session::open(&directory, cli.context)?;
    let rank = usize::try_from(cli.rank).map_err(|_| "rank does not fit a usize")?;
    if rank >= usize::try_from(plan.rank_count()).map_err(|_| "rank count does not fit a usize")? {
        return Err(format!(
            "rank {} is past the {} the plan loaded",
            cli.rank,
            plan.rank_count()
        )
        .into());
    }
    let mut devices: Vec<DeviceSession> = (0..plan.rank_count())
        .map(DeviceSession::open)
        .collect::<Result<_, _>>()?;
    let load: LoadReport = load_with(
        &mut plan,
        &directory,
        &LoadOptions::replica(cli.context),
        &mut devices,
    )?;
    eprintln!(
        "loaded {} ranks ({} bytes) in {:.1} s; generating on rank {}",
        load.ranks.len(),
        load.bytes_total,
        loaded_at.elapsed().as_secs_f64(),
        cli.rank,
    );
    let copies = load
        .ranks
        .get(rank)
        .ok_or_else(|| format!("rank {} was not loaded", cli.rank))?
        .copies
        .clone();
    let mut model = LoadedModel::open(&plan, &mut devices[rank], cli.rank, &copies)?;

    let started = Instant::now();
    let report = Generator::loaded(&mut model, &prompt_ids, &tokenizer, config)?.run()?;
    let elapsed = started.elapsed();

    println!("ids: {:?}", report.ids);
    println!(
        "stop: {} (prompt {} ids, final position {}, {} fed back)",
        report.reason,
        report.prompt_tokens,
        report.final_position,
        report.fed_back.len(),
    );
    println!("text:");
    println!("{}", report.text);
    eprintln!(
        "generated {} ids in {:.3} s ({:.2} s/id); stop {}",
        report.ids.len(),
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() / report.ids.len().max(1) as f64,
        StopReasonLabel(report.reason),
    );
    Ok(())
}

/// Chooses the sampler mode from the three numeric flags.
///
/// `temperature = 0` is greedy in every mode, so it is checked first and the
/// other two flags are not consulted. Above zero, `top_k > 0` takes precedence
/// over `top_p`; the chosen values go to the sampler, which names an invalid
/// value rather than defaulting it.
fn mode_from_flags(temperature: f32, top_p: f32, top_k: u32) -> Mode {
    if temperature == 0.0 {
        return Mode::Greedy;
    }
    if top_k > 0 {
        return Mode::TopK { temperature, top_k };
    }
    if top_p != 1.0 {
        return Mode::TopP { temperature, top_p };
    }
    Mode::Temperature { temperature }
}

/// Renders the prompt through the model's chat template unless `--raw` asked
/// for the text verbatim.
fn prompt_text(directory: &Path, cli: &Cli) -> Result<String, Box<dyn std::error::Error>> {
    if cli.raw {
        return Ok(cli.prompt.clone());
    }
    let template = ChatTemplate::from_file(directory.join("chat_template.jinja"))?;
    let messages = serde_json::json!([{ "role": "user", "content": cli.prompt }]);
    Ok(template.render(&RenderContext {
        messages: &messages,
        tools: None,
        add_generation_prompt: true,
        enable_thinking: None,
    })?)
}

/// Display adapter so the timing line names the reason in words even though
/// the stdout line uses the stable machine-friendly spelling.
struct StopReasonLabel(StopReason);

impl std::fmt::Display for StopReasonLabel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self.0 {
            StopReason::Eos => "the tokenizer's EOS id",
            StopReason::StopString => "a stop string",
            StopReason::MaxTokens => "the token budget",
            StopReason::ContextLimit => "the end of the context",
        })
    }
}
