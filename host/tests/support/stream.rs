//! The recorded greedy stream: what the measurement harness writes and the
//! offline evaluator reads.
//!
//! One `prompt <n>` line, then one token id per line: the prompt's ids
//! (`0..n`) and every id the unassisted greedy loop emitted after it. A
//! recorded stream is the unassisted loop's output, so any drafter's accept
//! rate against it is the accept rate the engine's round would have measured
//! (`engine::speculate::Round::accept` writes the target's own id at the first
//! disagreement, so the assisted stream is this stream id for id).

use std::path::Path;

/// A greedy stream recorded from the live engine: prompt, then emitted ids.
#[derive(Debug, Clone)]
pub struct RecordedStream {
    /// Length of the prompt's prefix of `ids`.
    pub prompt_len: usize,
    /// The prompt's ids followed by the ids the decode loop emitted.
    pub ids: Vec<u32>,
}

impl RecordedStream {
    /// The prompt's ids.
    pub fn prompt(&self) -> &[u32] {
        &self.ids[..self.prompt_len]
    }

    /// The ids the decode loop emitted: the first is the prefill's argmax.
    pub fn emitted(&self) -> &[u32] {
        &self.ids[self.prompt_len..]
    }

    /// Writes the stream to `path`.
    pub fn write(&self, path: &Path) {
        let mut text = format!("prompt {}\n", self.prompt_len);
        for id in &self.ids {
            text.push_str(&format!("{id}\n"));
        }
        std::fs::write(path, text).expect("writing the recorded stream");
    }

    /// Reads a stream `write` wrote.
    pub fn read(path: &Path) -> Self {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        let mut lines = text.lines();
        let header = lines.next().expect("a prompt line");
        let prompt_len = header
            .strip_prefix("prompt ")
            .expect("the first line is `prompt <n>`")
            .trim()
            .parse::<usize>()
            .expect("a prompt length");
        let ids: Vec<u32> = lines
            .filter(|line| !line.trim().is_empty())
            .map(|line| line.trim().parse::<u32>().expect("a token id"))
            .collect();
        assert!(
            prompt_len > 0 && prompt_len <= ids.len(),
            "a stream's prompt is a non-empty prefix of it"
        );
        Self { prompt_len, ids }
    }
}
