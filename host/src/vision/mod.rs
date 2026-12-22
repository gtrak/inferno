//! The CPU vision path (P4 of `SPEC-production-server-2026-12-17`, plan §7).
//!
//! **Why Rust and not Zig.** The tower is 0.90 GB of host-side BF16 weights and
//! a plain f32 GEMM over them: no device memory, no kernel, no planner term, and
//! no raw driver handle for `core/`'s safety argument to protect. The host crate
//! already owns the checkpoint's mappings, the safetensors parse and the tensor
//! placement, so the tower lives beside them and the core keeps only the one
//! change the splice needs (`sequence_open` with embedding-row overrides).
//!
//! The pieces, in the order a request uses them:
//!
//! * [`decode`] — image bytes (a `data:` URL or raw JPEG/PNG) to RGB8;
//! * [`preprocess`] — `smart_resize`, the antialias bicubic resize, the
//!   normalise and the patchify (16x16, temporal 2, merge-block order), the
//!   transcription of `Qwen2VLImageProcessorFast`;
//! * [`tower`] — the checkpoint's `model.visual.*` tensors: patch embedding,
//!   bilinear position-embedding interpolation, the 27-block ViT with axial
//!   2-D RoPE and `gelu_pytorch_tanh`, the merger to `out_hidden_size`;
//! * [`pool`] — the dedicated CPU thread pool the encode runs on;
//! * [`splice`] — the placeholder expansion and mRoPE positions the splice
//!   needs (the core's `sequence_open` with embedding-row overrides is the
//!   other half, not yet wired).
//!
//! The oracle is HF's `Qwen3VLVisionModel` in float32 on the same weights
//! (`tools/ref-trace/vision_tower_reference.py`); `host/tests/vision_encode.rs`
//! gates the tower on it.

pub mod decode;
pub mod pool;
pub mod preprocess;
pub mod splice;
pub mod tower;

use std::fmt;

/// Anything the vision path refuses or fails to do.
#[derive(Debug)]
pub enum VisionError {
    /// A filesystem read failed.
    Io(std::io::Error),
    /// The checkpoint's index or config is malformed or names the wrong shape.
    Checkpoint(String),
    /// The tower has a tensor the model does not, or lacks one it needs.
    Tensor(String),
    /// The image bytes are not a JPEG or PNG this decoder can read.
    Image(String),
    /// A `data:` URL that is not `data:<mime>;base64,<payload>`.
    DataUrl(String),
    /// The image is outside the accepted pixel budget or aspect ratio.
    Bounds(String),
    /// The patch matrix does not match the grid it was encoded for.
    Shape(String),
}

impl fmt::Display for VisionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VisionError::Io(error) => write!(formatter, "vision: {error}"),
            VisionError::Checkpoint(what) => write!(formatter, "vision checkpoint: {what}"),
            VisionError::Tensor(what) => write!(formatter, "vision tensor: {what}"),
            VisionError::Image(what) => write!(formatter, "vision image: {what}"),
            VisionError::DataUrl(what) => write!(formatter, "vision data URL: {what}"),
            VisionError::Bounds(what) => write!(formatter, "vision bounds: {what}"),
            VisionError::Shape(what) => write!(formatter, "vision shape: {what}"),
        }
    }
}

impl std::error::Error for VisionError {}

impl From<std::io::Error> for VisionError {
    fn from(error: std::io::Error) -> VisionError {
        VisionError::Io(error)
    }
}
