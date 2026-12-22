//! Prompt expansion and mRoPE positions for image rows (P4, the splice's
//! prefill half).
//!
//! The chat template renders **one** `<|vision_start|><|image_pad|><|vision_end|>`
//! per image (see the checkpoint's `chat_template.jinja`); the processor — us —
//! expands the single `<|image_pad|>` to the image's merged token count
//! `(grid_h/merge) * (grid_w/merge)` (vLLM's
//! `get_image_replacement_qwen3vl`) and gives every row its mRoPE `(t, h, w)`
//! position (`Qwen3VLModel.get_rope_index`):
//!
//! * a text row is `(p, p, p)` and `p += 1`;
//! * an image's merged rows are `(p, p + r, p + c)` for the merged grid's
//!   row-major `(r, c)` (frame `f` adds to `t` for a video); afterwards
//!   `p += max(frames, rows, cols)` — the image's block advances `p` by its
//!   longer side, which is what the model's `mrope_position_delta` is.
//!
//! `host/tests/fixtures/vision/mrope_golden.json` holds the reference's own
//! output for a two-image prompt (`tools/ref-trace/vision_mrope_reference.py`).

use std::ops::Range;

use crate::vision::VisionError;
use crate::vision::preprocess::PatchGrid;
use crate::vision::tower::VisionConfig;

/// Where one image's merged tokens landed in an expanded prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageSpan {
    /// The expanded prompt's rows that carry this image's embeddings, in
    /// merger order: frame, then merged row, then merged column.
    pub rows: Range<usize>,
    /// Frames (1 for an image), merged rows and merged columns of the grid.
    pub frames: usize,
    pub rows_per_frame: usize,
    pub cols_per_frame: usize,
}

/// A prompt with every image placeholder expanded, its rows' embeddings
/// sources and its mRoPE positions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedPrompt {
    /// Token ids, with `image_token_id` repeated once per merged image token.
    pub tokens: Vec<u32>,
    /// One span per image, in prompt order (the same order the tower encodes).
    pub images: Vec<ImageSpan>,
    /// mRoPE `(t, h, w)` per row of `tokens`.
    pub positions: Vec<[u32; 3]>,
}

impl ExpandedPrompt {
    /// Rows in the expanded prompt.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Always false: a prompt with no tokens is refused by `expand_prompt`'s
    /// caller (the engine's `open` refuses an empty prompt).
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// The number of merged tokens one image occupies: `frames * (h/merge) * (w/merge)`.
pub fn image_tokens(grid: &PatchGrid, config: &VisionConfig) -> usize {
    let merge = config.merge_size as u32;
    (grid.t as usize) * (grid.h as usize / merge as usize) * (grid.w as usize / merge as usize)
}

/// Expands `tokens`' `<|image_pad|>` placeholders against `grids` (one per
/// image, in prompt order) and computes the mRoPE position of every expanded
/// row.
///
/// Refuses a placeholder count that does not match `grids`, and a grid whose
/// sides are not a whole number of merge blocks.
pub fn expand_prompt(
    tokens: &[u32],
    config: &VisionConfig,
    grids: &[PatchGrid],
) -> Result<ExpandedPrompt, VisionError> {
    let placeholder = config.image_token_id;
    let merge = config.merge_size as u32;
    let mut expanded = ExpandedPrompt {
        tokens: Vec::with_capacity(tokens.len()),
        images: Vec::with_capacity(grids.len()),
        positions: Vec::with_capacity(tokens.len()),
    };
    let mut next_grid = 0usize;
    let mut base = 0u32;
    for &id in tokens {
        if id != placeholder {
            expanded.tokens.push(id);
            expanded.positions.push([base, base, base]);
            base += 1;
            continue;
        }
        let grid = grids.get(next_grid).ok_or_else(|| {
            VisionError::Shape(format!(
                "the prompt has an image placeholder past the {} image(s)",
                grids.len()
            ))
        })?;
        next_grid += 1;
        if grid.t == 0 || grid.h == 0 || grid.w == 0 || grid.h % merge != 0 || grid.w % merge != 0 {
            return Err(VisionError::Shape(format!(
                "image grid {}x{}x{} is not a whole number of {merge}-wide merge blocks",
                grid.t, grid.h, grid.w
            )));
        }
        let rows = grid.h / merge;
        let cols = grid.w / merge;
        let start = expanded.tokens.len();
        for frame in 0..grid.t {
            for row in 0..rows {
                for col in 0..cols {
                    expanded.tokens.push(placeholder);
                    expanded
                        .positions
                        .push([base + frame, base + row, base + col]);
                }
            }
        }
        expanded.images.push(ImageSpan {
            rows: start..expanded.tokens.len(),
            frames: grid.t as usize,
            rows_per_frame: rows as usize,
            cols_per_frame: cols as usize,
        });
        base += grid.t.max(rows).max(cols);
    }
    if next_grid != grids.len() {
        return Err(VisionError::Shape(format!(
            "the prompt has {next_grid} image placeholder(s) but {} image(s) were supplied",
            grids.len()
        )));
    }
    Ok(expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> VisionConfig {
        VisionConfig {
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            heads: 16,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            out_hidden_size: 2560,
            num_position_embeddings: 2304,
            image_token_id: 248056,
            video_token_id: 248057,
            vision_start_token_id: 248053,
            vision_end_token_id: 248054,
        }
    }

    #[test]
    fn a_text_only_prompt_gets_linear_positions_and_no_spans() {
        let expanded = expand_prompt(&[10, 11, 12], &config(), &[]).expect("expands");
        assert_eq!(expanded.tokens, vec![10, 11, 12]);
        assert_eq!(expanded.positions, vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]]);
        assert!(expanded.images.is_empty());
    }

    #[test]
    fn one_placeholder_expands_to_the_merged_grid_and_advances_by_the_longer_side() {
        // Patch grid 4 x 6 -> merged 2 x 3 = 6 tokens from base 1.
        let ids = [7u32, 248056, 8];
        let grid = PatchGrid { t: 1, h: 4, w: 6 };
        let expanded = expand_prompt(&ids, &config(), &[grid]).expect("expands");
        assert_eq!(
            expanded.tokens,
            vec![7, 248056, 248056, 248056, 248056, 248056, 248056, 8]
        );
        assert_eq!(expanded.images.len(), 1);
        assert_eq!(expanded.images[0].rows, 1..7);
        assert_eq!(
            (
                expanded.images[0].rows_per_frame,
                expanded.images[0].cols_per_frame
            ),
            (2, 3)
        );
        // base = 1: rows (0,0),(0,1),(0,2),(1,0),(1,1),(1,2) -> (t, h, w)
        assert_eq!(
            &expanded.positions[1..7],
            &[
                [1, 1, 1],
                [1, 1, 2],
                [1, 1, 3],
                [1, 2, 1],
                [1, 2, 2],
                [1, 2, 3],
            ]
        );
        // The text row after the image starts at 1 + max(2, 3) = 4.
        assert_eq!(expanded.positions[7], [4, 4, 4]);
    }

    #[test]
    fn a_placeholder_count_mismatch_refuses_both_ways() {
        let grid = PatchGrid { t: 1, h: 4, w: 6 };
        let too_many = expand_prompt(&[248056, 248056], &config(), &[grid]);
        assert!(
            matches!(too_many, Err(VisionError::Shape(_))),
            "{too_many:?}"
        );
        let too_few = expand_prompt(&[248056], &config(), &[grid, grid]);
        assert!(matches!(too_few, Err(VisionError::Shape(_))), "{too_few:?}");
    }

    #[test]
    fn an_unaligned_grid_is_refused() {
        let grid = PatchGrid { t: 1, h: 3, w: 6 };
        let refused = expand_prompt(&[248056], &config(), &[grid]);
        assert!(matches!(refused, Err(VisionError::Shape(_))), "{refused:?}");
    }

    #[test]
    fn image_tokens_is_frames_times_the_merged_grid() {
        let grid = PatchGrid { t: 1, h: 16, w: 12 };
        assert_eq!(image_tokens(&grid, &config()), 8 * 6);
        assert_eq!(grid.tokens(), 8 * 6);
    }
}
