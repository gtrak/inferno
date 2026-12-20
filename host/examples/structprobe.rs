//! The served structured prompt's suffix drafter, probed **device-free**
//! (W15-STRUCTDRAFT, `.agents/tasks/w15-structdraft-2026-12-20.md`).
//!
//! It renders the harness's structured prompt through the checkpoint's own
//! `chat_template.jinja`, tokenizes it and a reply, and then prints two things
//! over that stream:
//!
//! 1. **the per-round trace** of `SuffixDrafter::propose` + `Round::accept` —
//!    the trailing gram's match length, the drafts the matcher proposed, the
//!    ids the target actually wrote, and how many drafts stood;
//! 2. **the depth × `min_match` table** under the round model W13-SPEC fitted
//!    on the served structured arm (a plain one-row round 19.8 ms, a draft
//!    round 19.8 + 7.0 k ms, suffix drafts cost no model pass), which is how
//!    the agreement bound was priced before any GPU arm was run.
//!
//! Nothing here touches a device: it reads `tokenizer.json` and
//! `chat_template.jinja`. The reply is the served control's own
//! (`server/tests/mtp_server_throughput.rs` prints it with its ids); the
//! default below is that reply, truncated at the harness's `max_tokens 32`.
//!
//! ```text
//! INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
//!     cargo run --release -p inferno-host --example structprobe
//! ```

use std::path::PathBuf;

use inferno_host::engine::speculate::Round;
use inferno_host::engine::suffix::{SuffixConfig, SuffixDrafter};
use inferno_host::load::pipeline::checkpoint_directory;
use inferno_host::template::{ChatTemplate, RenderContext};
use inferno_host::tokenizer::Tokenizer;

/// The harness's structured prompt (`mtp_server_throughput.rs`, `STRUCTURED`).
const STRUCTURED: &str = "Record each ledger row as one JSON object with exactly these keys: \
\"date\", \"vendor\", \"amount\", \"currency\", \"status\". Already recorded:\n\
{\"date\":\"2024-01-15\",\"vendor\":\"Acme Corp\",\"amount\":1200.00,\"currency\":\"EUR\",\"status\":\"open\"}\n\
{\"date\":\"2024-01-16\",\"vendor\":\"Globex Ltd\",\"amount\":840.50,\"currency\":\"EUR\",\"status\":\"open\"}\n\
{\"date\":\"2024-01-17\",\"vendor\":\"Initech GmbH\",\"amount\":2310.75,\"currency\":\"EUR\",\"status\":\"open\"}\n\
Record row 4: 2024-01-18, Contoso Inc, 1550.25. Answer with the JSON object and nothing else.";

/// The served control's greedy reply to it, cut at the harness's `max_tokens`
/// 32 (`mtp_server_throughput.rs` prints the text and its re-encoded ids; the
/// ids below are the control's own).
const REPLY: &str = "{\"date\":\"2024-01-18\",\"vendor\":\"Contoso Inc\",\"amount\":1550.25,\
\"currency\":\"EUR\",\"status\":\"open\"}";

/// The harness's `max_tokens` for the structured prompt: the reply is cut
/// there, and a round that crosses the cut still emits its accepted drafts.
const REPLY_TOKENS: usize = 32;

/// The plain one-row round's wall on the served structured prompt (ms).
const PLAIN_MS: f64 = 19.8;
/// The marginal verify row on the served structured prompt (ms): W13-SPEC's
/// `V(k) = 20.86 + 7.075 k` fitted on the fixed-depth arms.
const ROW_MS: f64 = 7.0;

fn main() {
    let directory: PathBuf = checkpoint_directory().expect("INFERNO_MODEL_DIR");
    let tokenizer = Tokenizer::from_model_directory(&directory).expect("the tokenizer");
    let template =
        ChatTemplate::from_file(directory.join("chat_template.jinja")).expect("the template");
    let messages = serde_json::json!([{"role": "user", "content": STRUCTURED}]);
    let rendered = template
        .render(&RenderContext {
            messages: &messages,
            tools: None,
            add_generation_prompt: true,
            enable_thinking: Some(false),
        })
        .expect("the template renders");
    let prompt = tokenizer.encode(&rendered).expect("the prompt encodes");
    println!("prompt: {} tokens", prompt.len());

    let reply_text = std::env::args().nth(1).unwrap_or_else(|| REPLY.to_owned());
    let reply: Vec<u32> = tokenizer
        .encode(&reply_text)
        .expect("the reply encodes")
        .into_iter()
        .take(REPLY_TOKENS)
        .collect();
    println!("reply: {} tokens", reply.len());
    for (index, id) in reply.iter().enumerate() {
        println!("  reply[{index:2}] {id:6} {:?}", tokenizer.decode(&[*id]));
    }

    let drafts = env_usize("DRAFTS", 4);
    let min_match = env_usize("MIN_MATCH", 3);
    trace(&tokenizer, &prompt, &reply, drafts, min_match);
    sweep(&prompt, &reply);
}

/// One environment number, or `default` when unset.
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// The per-round trace of the drafter over `prompt ++ reply`: what the matcher
/// proposed and what the target actually wrote.
fn trace(tokenizer: &Tokenizer, prompt: &[u32], reply: &[u32], drafts: usize, min_match: usize) {
    let mut drafter = SuffixDrafter::new(SuffixConfig {
        drafts,
        min_match,
        ..SuffixConfig::default()
    });
    drafter.push_all(prompt);
    let mut out = vec![0u32; drafts + 1];
    let mut cursor = 0usize;
    let mut emitted = 0usize;
    println!("\n=== suffix drafter over prompt + reply (drafts {drafts}, min_match {min_match})");
    while cursor + 1 < reply.len() {
        let pending = reply[cursor];
        drafter.push(pending);
        let found = drafter.propose();
        let (matched, mut round_drafts) = match found {
            Some(found) => (found.matched, found.drafts),
            None => (0, Vec::new()),
        };
        // A round never drafts past the reply the trace can check it against.
        let rows_after = reply.len() - (cursor + 1);
        round_drafts.truncate(rows_after - 1);
        let verified: Vec<u32> = (0..=round_drafts.len())
            .map(|offset| reply[cursor + 1 + offset])
            .collect();
        let accepted = Round {
            drafts: &round_drafts,
            verified: &verified,
        }
        .accept(&mut out[..round_drafts.len() + 1])
        .expect("a well-shaped round");
        let stood = usize::try_from(accepted.drafted).expect("a drafted count");
        let take = usize::try_from(accepted.emitted).expect("an emitted count");
        println!(
            "round cursor {cursor:2} pending {:6} {:?}: matched {matched:2}, drafts {} {:?} \
             target {:?} stood {stood} take {take}",
            pending,
            tokenizer.decode(&[pending]),
            round_drafts.len(),
            round_drafts
                .iter()
                .map(|id| tokenizer.decode(&[*id]))
                .collect::<Vec<String>>(),
            verified
                .iter()
                .map(|id| tokenizer.decode(&[*id]))
                .collect::<Vec<String>>(),
        );
        if stood > 0 {
            drafter.push_all(&out[..stood]);
        }
        cursor += take;
        emitted += take;
    }
    println!("emitted {emitted} ids over the reply");
}

/// The depth × `min_match` table under the measured round model: what a served
/// suffix-only arm would read at each setting over this reply.
fn sweep(prompt: &[u32], reply: &[u32]) {
    println!("\n=== the round model over the reply (plain {PLAIN_MS} ms + {ROW_MS} ms a row)");
    for min_match in [2usize, 3, 4, 5] {
        for drafts in [1usize, 2, 3, 4, 6, 8] {
            let (rounds, ids, cost, proposing, wasted) = run(prompt, reply, drafts, min_match);
            println!(
                "min_match {min_match} drafts {drafts}: {rounds:3} rounds, {ids:3} ids \
                 {:.2} ids/round, {cost:6.1} ms = {:5.1} t/s, {proposing} proposing \
                 ({wasted} kept nothing)",
                ids as f64 / rounds as f64,
                1000.0 * ids as f64 / cost,
            );
        }
    }
}

/// Runs the suffix-only drafted loop over `reply` under the round model:
/// returns `(rounds, ids, cost_ms, proposing_rounds, zero_value_rounds)`.
fn run(
    prompt: &[u32],
    reply: &[u32],
    drafts: usize,
    min_match: usize,
) -> (usize, usize, f64, usize, usize) {
    let mut drafter = SuffixDrafter::new(SuffixConfig {
        drafts,
        min_match,
        ..SuffixConfig::default()
    });
    drafter.push_all(prompt);
    let mut cursor = 0usize;
    let mut rounds = 0usize;
    let mut ids = 0usize;
    let mut cost = 0.0_f64;
    let mut proposing = 0usize;
    let mut wasted = 0usize;
    while cursor + 1 < reply.len() {
        let pending = reply[cursor];
        drafter.push(pending);
        let mut round_drafts = match drafter.propose() {
            Some(found) => found.drafts,
            None => Vec::new(),
        };
        let rows_after = reply.len() - (cursor + 1);
        round_drafts.truncate(rows_after - 1);
        let mut stood = 0usize;
        for (index, draft) in round_drafts.iter().enumerate() {
            if reply[cursor + 1 + index] == *draft {
                stood += 1;
            } else {
                break;
            }
        }
        let take = 1 + stood;
        rounds += 1;
        ids += take;
        cost += PLAIN_MS + ROW_MS * round_drafts.len() as f64;
        if !round_drafts.is_empty() {
            proposing += 1;
            if stood == 0 {
                wasted += 1;
            }
        }
        drafter.push_all(&round_drafts[..stood]);
        cursor += take;
    }
    (rounds, ids, cost, proposing, wasted)
}
