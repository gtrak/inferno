//! Tokenise text with the checkpoint's own tokenizer and print the ids comma
//! separated: the prompt source for an arm that needs a prompt the published
//! trace does not carry.
//!
//! The concurrency study (`concurrency-residency-2026-12-17.md`) needs N
//! *distinct* decode prompts, and the two the tree carries are
//! `host/tests/real_decode.rs`'s `TRACE_IDS[0..16]` and `[20..36]`. Nothing here
//! touches a device: it reads `tokenizer.json` and writes ids.
//!
//! ```text
//! INFERNO_MODEL_DIR=~/models/qwen38-flash-next-nvfp4 \
//!     cargo run --release -p inferno-host --example tokenize -- "some text"
//! ```

use std::process::ExitCode;

use inferno_host::load::pipeline::checkpoint_directory;
use inferno_host::tokenizer::Tokenizer;

/// First `--tokens` ids of the encoded text, or every id it encodes to.
fn main() -> ExitCode {
    let mut tokens: usize = 16;
    let mut parts: Vec<String> = Vec::new();
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == "--tokens" {
            let Some(count) = arguments.next() else {
                eprintln!("tokenize: --tokens needs a count");
                return ExitCode::FAILURE;
            };
            match count.parse::<usize>() {
                Ok(parsed) if parsed > 0 => tokens = parsed,
                _ => {
                    eprintln!("tokenize: --tokens must be a positive number, not {count}");
                    return ExitCode::FAILURE;
                }
            }
        } else if argument == "--raw" {
            // Every id, no truncation: the flag is the absence of `--tokens`.
            tokens = usize::MAX;
        } else {
            parts.push(argument);
        }
    }
    let Some(directory) = checkpoint_directory() else {
        eprintln!("tokenize: INFERNO_MODEL_DIR must name the checkpoint directory");
        return ExitCode::FAILURE;
    };
    let tokenizer = match Tokenizer::from_model_directory(&directory) {
        Ok(tokenizer) => tokenizer,
        Err(error) => {
            eprintln!("tokenize: the tokenizer did not load: {error}");
            return ExitCode::FAILURE;
        }
    };
    let text = parts.join(" ");
    let ids = match tokenizer.encode(&text) {
        Ok(ids) => ids,
        Err(error) => {
            eprintln!("tokenize: the encode failed: {error}");
            return ExitCode::FAILURE;
        }
    };
    if ids.is_empty() {
        eprintln!("tokenize: the text encoded to zero ids");
        return ExitCode::FAILURE;
    }
    let take = tokens.min(ids.len());
    let text: Vec<String> = ids[..take].iter().map(u32::to_string).collect();
    println!("{}", text.join(","));
    ExitCode::SUCCESS
}
