//! Image to patch matrix: the vision tower's preprocessor (`Qwen2VLImageProcessorFast`
//! as the checkpoint's `preprocessor_config.json` names it).
//!
//! Every constant here is the checkpoint's own (`preprocessor_config.json` and
//! `vision_config`): patch 16, temporal patch 2, merge 2, mean/std 0.5,
//! `shortest_edge` 65,536 px (256x256) and `longest_edge` 16,777,216 px. The
//! reference is `tools/ref-trace/vision_fixture.py` (a numpy transcription, the
//! committed `pixel_values` in `host/tests/fixtures/vision`).
//!
//! The two things a wrong transcription gets silently wrong are both here:
//!
//! * **patch order** — rows come in spatial-merge block order
//!   `(block_row, block_col, in_row, in_col)`, not raster order, because the
//!   merger concatenates each consecutive group of four rows into one token;
//! * **the intra-patch layout** — `(channel, temporal, ky, kx)`, with the
//!   temporal tap duplicated for a still image, because the `Conv3d` weight is
//!   stored `[out, C, kT, kH, kW]`.

use crate::vision::VisionError;

/// Spatial patch edge (`vision_config.patch_size`).
pub const PATCH_SIZE: u32 = 16;

/// Temporal patch depth (`vision_config.temporal_patch_size`).
pub const TEMPORAL_PATCH_SIZE: u32 = 2;

/// Spatial merge factor (`vision_config.spatial_merge_size`).
pub const SPATIAL_MERGE_SIZE: u32 = 2;

/// The alignment a resized image is kept to: `patch * merge = 32`.
pub const RESIZE_FACTOR: u32 = PATCH_SIZE * SPATIAL_MERGE_SIZE;

/// `preprocessor_config.json` `size.shortest_edge`: 256x256 px.
pub const MIN_PIXELS: u64 = 65_536;

/// `preprocessor_config.json` `size.longest_edge`: 4096x4096 px. The
/// preprocessor's own bound; a server normally sets a tighter budget.
pub const MAX_PIXELS: u64 = 16_777_216;

/// Channel normalisation, `image_mean` / `image_std`.
pub const IMAGE_MEAN: [f32; 3] = [0.5, 0.5, 0.5];
pub const IMAGE_STD: [f32; 3] = [0.5, 0.5, 0.5];

/// Values per patch row: `in_channels * temporal * patch * patch`.
pub const PATCH_DIM: usize = (3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE) as usize;

/// An RGB8 image, row-major, three bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Rgb {
    /// Builds an image, refusing a buffer that is not exactly `w * h * 3` bytes.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Rgb, VisionError> {
        let want = width as usize * height as usize * 3;
        if pixels.len() != want {
            return Err(VisionError::Shape(format!(
                "an {width}x{height} RGB image is {want} bytes, got {}",
                pixels.len()
            )));
        }
        Ok(Rgb {
            width,
            height,
            pixels,
        })
    }

    fn pixel(&self, x: u32, y: u32, channel: usize) -> f32 {
        let at = (y as usize * self.width as usize + x as usize) * 3 + channel;
        f32::from(self.pixels[at])
    }
}

/// The patch grid (`grid_thw`) of one image: temporal, height, width in patches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchGrid {
    pub t: u32,
    pub h: u32,
    pub w: u32,
}

impl PatchGrid {
    /// Patch rows in the matrix: `t * h * w`.
    pub fn patches(&self) -> usize {
        (self.t as usize) * (self.h as usize) * (self.w as usize)
    }

    /// Tokens the merger produces: one per `merge_size`-by-`merge_size` block.
    pub fn tokens(&self) -> usize {
        let m = SPATIAL_MERGE_SIZE as usize;
        (self.t as usize) * (self.h as usize / m) * (self.w as usize / m)
    }
}

/// `smart_resize`: the resized `(width, height)`, both multiples of
/// [`RESIZE_FACTOR`], aspect kept, total pixels inside `[min_pixels, max_pixels]`.
///
/// Python's `round()` is ties-to-even and `math.floor`/`math.ceil` are exact,
/// so this uses [`f64::round_ties_even`]; a bare `f64::round` would differ on a
/// `(n + 0.5) * factor` image.
pub fn resized_size(
    width: u32,
    height: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), VisionError> {
    if width == 0 || height == 0 {
        return Err(VisionError::Bounds("a zero-sized image".to_owned()));
    }
    let (w, h) = (width as f64, height as f64);
    if w.max(h) / w.min(h) > 200.0 {
        return Err(VisionError::Bounds(format!(
            "aspect ratio {:.1} exceeds 200",
            w.max(h) / w.min(h)
        )));
    }
    let factor = RESIZE_FACTOR as f64;
    let round_to = |x: f64| (x / factor).round_ties_even() * factor;
    let mut w_bar = round_to(w);
    let mut h_bar = round_to(h);
    // The comparisons are on pixel products; u64 is exact here.
    let product = |a: f64, b: f64| (a as u64).saturating_mul(b as u64);
    if product(w_bar, h_bar) > max_pixels {
        let beta = ((w * h) / max_pixels as f64).sqrt();
        h_bar = factor.max((h / beta / factor).floor() * factor);
        w_bar = factor.max((w / beta / factor).floor() * factor);
    } else if product(w_bar, h_bar) < min_pixels {
        let beta = (min_pixels as f64 / (w * h)).sqrt();
        h_bar = (h * beta / factor).ceil() * factor;
        w_bar = (w * beta / factor).ceil() * factor;
    }
    Ok((w_bar as u32, h_bar as u32))
}

/// The bicubic kernel (`a = -0.5`), the one torchvision and PIL share.
fn cubic(distance: f64) -> f64 {
    const A: f64 = -0.5;
    let x = distance.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// The separable taps one output sample reads from `src_len` -> `dst_len`.
///
/// Antialiasing is what scales the kernel's support and its argument by
/// `max(1, src/dst)`: that is torchvision's `antialias=True`, which is what
/// `Qwen2VLImageProcessorFast` resizes with (the plain PIL path does not scale
/// the kernel). Weights are normalised to sum 1.
fn axis_taps(src_len: usize, dst_len: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = src_len as f64 / dst_len as f64;
    let fscale = scale.max(1.0);
    let support = 2.0 * fscale;
    let mut out = Vec::with_capacity(dst_len);
    for o in 0..dst_len {
        let center = (o as f64 + 0.5) * scale;
        let lo = ((center - support + 0.5) as i64).max(0) as usize;
        let hi = ((center + support + 0.5) as i64)
            .min(src_len as i64)
            .max(lo as i64) as usize;
        let mut weights: Vec<f32> = (lo..hi)
            .map(|i| cubic((i as f64 - center + 0.5) / fscale) as f32)
            .collect();
        let total: f32 = weights.iter().sum();
        if total != 0.0 {
            for weight in &mut weights {
                *weight /= total;
            }
        }
        out.push((lo, weights));
    }
    out
}

/// Resizes `src` to `width x height` with the antialias bicubic filter, both
/// axes in f32 and one clamp + ties-to-even round back to u8 — the order
/// torchvision applies them (`tvF.resize(..., BICUBIC, antialias=True)`).
pub fn resize_bicubic(src: &Rgb, width: u32, height: u32) -> Rgb {
    let (src_w, src_h) = (src.width as usize, src.height as usize);
    let (dst_w, dst_h) = (width as usize, height as usize);
    if (src_w, src_h) == (dst_w, dst_h) {
        return src.clone();
    }
    // Both passes in f32: the horizontal one produces `mid_w x src_h`, the
    // vertical one `dst_w x dst_h`, and only the final buffer is clamped and
    // rounded to u8.
    let (mid_w, mid): (usize, Vec<f32>) = if dst_w != src_w {
        let taps = axis_taps(src_w, dst_w);
        let mut mid = vec![0f32; src_h * dst_w * 3];
        for (x, (lo, weights)) in taps.iter().enumerate() {
            for y in 0..src_h {
                let mut acc = [0f32; 3];
                for (i, weight) in weights.iter().enumerate() {
                    let at = (y * src_w + lo + i) * 3;
                    acc[0] += weight * f32::from(src.pixels[at]);
                    acc[1] += weight * f32::from(src.pixels[at + 1]);
                    acc[2] += weight * f32::from(src.pixels[at + 2]);
                }
                let at = (y * dst_w + x) * 3;
                mid[at..at + 3].copy_from_slice(&acc);
            }
        }
        (dst_w, mid)
    } else {
        (
            src_w,
            src.pixels.iter().map(|&byte| f32::from(byte)).collect(),
        )
    };
    let values: Vec<f32> = if dst_h != src_h {
        let taps = axis_taps(src_h, dst_h);
        let mut out = vec![0f32; dst_w * dst_h * 3];
        for (y, (lo, weights)) in taps.iter().enumerate() {
            for x in 0..mid_w {
                let mut acc = [0f32; 3];
                for (i, weight) in weights.iter().enumerate() {
                    let at = ((lo + i) * mid_w + x) * 3;
                    acc[0] += weight * mid[at];
                    acc[1] += weight * mid[at + 1];
                    acc[2] += weight * mid[at + 2];
                }
                let at = (y * mid_w + x) * 3;
                out[at..at + 3].copy_from_slice(&acc);
            }
        }
        out
    } else {
        mid
    };
    let pixels: Vec<u8> = values
        .iter()
        .map(|value| value.clamp(0.0, 255.0).round_ties_even() as u8)
        .collect();
    Rgb {
        width: dst_w as u32,
        height: dst_h as u32,
        pixels,
    }
}

/// The per-patch `(row, col)` of patch row `index`, in spatial-merge block
/// order — the inverse of the merger's `(block_row, block_col, in_row, in_col)`
/// reorder (`vision_utils.get_vision_interpolation_indices_and_weights`'s
/// decode, and `get_vision_position_ids`'s layout).
pub fn patch_position(index: usize, grid: &PatchGrid) -> (u32, u32) {
    let merge = SPATIAL_MERGE_SIZE as usize;
    let blocks_w = grid.w as usize / merge;
    let within = index % (grid.h as usize * grid.w as usize);
    let in_col = within % merge;
    let in_row = (within / merge) % merge;
    let block_col = (within / (merge * merge)) % blocks_w;
    let block_row = within / (merge * merge * blocks_w);
    (
        (block_row * merge + in_row) as u32,
        (block_col * merge + in_col) as u32,
    )
}

/// The `[n, 1536]` patch matrix of a resized image: normalised
/// `(x/255 - mean)/std` in `(channel, temporal, ky, kx)` order, temporal
/// duplicated for the still frame, rows in spatial-merge block order.
pub fn patchify(rgb: &Rgb) -> Result<(PatchGrid, Vec<f32>), VisionError> {
    let patch = PATCH_SIZE as usize;
    let merge = SPATIAL_MERGE_SIZE as usize;
    let temporal = TEMPORAL_PATCH_SIZE as usize;
    let (gw, gh) = (rgb.width as usize / patch, rgb.height as usize / patch);
    if gw == 0 || gh == 0 || gw % merge != 0 || gh % merge != 0 {
        return Err(VisionError::Bounds(format!(
            "{}x{} is not a whole number of {merge}-wide merge blocks of {patch}px patches",
            rgb.width, rgb.height
        )));
    }
    let grid = PatchGrid {
        t: 1,
        h: gh as u32,
        w: gw as u32,
    };
    let mut out = vec![0f32; grid.patches() * PATCH_DIM];
    let mut row = 0usize;
    for block_row in 0..gh / merge {
        for block_col in 0..gw / merge {
            for in_row in 0..merge {
                for in_col in 0..merge {
                    let y0 = (block_row * merge + in_row) * patch;
                    let x0 = (block_col * merge + in_col) * patch;
                    let dest = &mut out[row * PATCH_DIM..(row + 1) * PATCH_DIM];
                    let mut at = 0usize;
                    for c in 0..3 {
                        for _tap in 0..temporal {
                            for ky in 0..patch {
                                for kx in 0..patch {
                                    let value = rgb.pixel((x0 + kx) as u32, (y0 + ky) as u32, c);
                                    dest[at] = (value / 255.0 - IMAGE_MEAN[c]) / IMAGE_STD[c];
                                    at += 1;
                                }
                            }
                        }
                    }
                    debug_assert_eq!(at, PATCH_DIM);
                    row += 1;
                }
            }
        }
    }
    debug_assert_eq!(row, grid.patches());
    Ok((grid, out))
}

/// The whole preprocess: `smart_resize` to the pixel budget, the antialias
/// bicubic resize when the size moves, then [`patchify`].
pub fn preprocess(rgb: &Rgb, max_pixels: u64) -> Result<(PatchGrid, Vec<f32>), VisionError> {
    let (width, height) = resized_size(rgb.width, rgb.height, MIN_PIXELS, max_pixels)?;
    let resized = resize_bicubic(rgb, width, height);
    patchify(&resized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_the_reference_arithmetic() {
        // Expected values are Python's `smart_resize` at this checkpoint's
        // constants (min 65,536 px, factor 32).
        let cases: [(u32, u32, u32, u32); 5] = [
            (256, 256, 256, 256),     // exactly the floor: untouched
            (300, 200, 320, 224),     // below the floor: upscaled to it
            (100, 60, 352, 224),      // small: upscaled, aspect kept
            (1600, 1200, 1600, 1216), // 1200/32 = 37.5 rounds ties-to-even to 38
            (64, 64, 256, 256),       // tiny square
        ];
        for (w, h, want_w, want_h) in cases {
            let got = resized_size(w, h, MIN_PIXELS, MAX_PIXELS).expect("bounds are fine");
            assert_eq!((got.0, got.1), (want_w, want_h), "{w}x{h}");
        }
    }

    #[test]
    fn smart_resize_falls_under_the_pixel_cap() {
        // 2048x1024 = 2,097,152 px; a 1 Mpx cap floors both sides by the same
        // beta = sqrt(px / cap) and re-aligns to 32 (Python: (1440, 704)).
        let (w, h) = resized_size(2048, 1024, MIN_PIXELS, 1_048_576).expect("in bounds");
        assert_eq!((w, h), (1440, 704));
        assert!(
            u64::from(w) * u64::from(h) <= 1_048_576,
            "still over the cap"
        );
    }

    #[test]
    fn smart_resize_refuses_an_extreme_aspect_ratio() {
        let refused = resized_size(4000, 10, MIN_PIXELS, MAX_PIXELS);
        assert!(
            matches!(refused, Err(VisionError::Bounds(_))),
            "{refused:?}"
        );
    }

    #[test]
    fn patches_are_in_merge_block_order_with_the_conv3d_layout() {
        // A 32x32 image (one merge block, 2x2 patches) where each pixel's
        // channel value encodes its coordinate: the row for patch (block 0,
        // in_row r, in_col c) starts with the (c*16, r*16) pixel of channel 0
        // and the temporal tap duplicates it.
        let (w, h) = (32u32, 32u32);
        let mut pixels = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let at = ((y * w + x) * 3) as usize;
                pixels[at] = y as u8; // R = row, G = col, B = 0
                pixels[at + 1] = x as u8;
            }
        }
        let rgb = Rgb::new(w, h, pixels).expect("buffer size");
        let (grid, patches) = patchify(&rgb).expect("32x32 is one merge block");
        assert_eq!(grid, PatchGrid { t: 1, h: 2, w: 2 });
        assert_eq!(patches.len(), 4 * PATCH_DIM);
        // Row 3 is (block 0, in_row 1, in_col 1) -> the top-left pixel of that
        // patch is (x = 16, y = 16). Normalised: 16/255 -> (16/255 - 0.5)/0.5.
        let want = (16.0f32 / 255.0 - 0.5) / 0.5;
        let row3 = &patches[3 * PATCH_DIM..4 * PATCH_DIM];
        assert_eq!(row3[0], want, "channel 0, tap 0, ky 0, kx 0");
        // The temporal tap repeats the frame: the second 16*16 block is the
        // same value as the first.
        let tap = 16 * 16;
        assert_eq!(row3[tap], want, "channel 0, tap 1, ky 0, kx 0");
        // Channel 1 starts after both temporal taps of channel 0: G = col = 16.
        assert_eq!(row3[2 * tap], want, "channel 1 starts at 2 * patch");
    }

    #[test]
    fn an_unchanged_size_is_not_resampled() {
        let rgb = Rgb::new(32, 32, vec![7u8; 32 * 32 * 3]).expect("buffer size");
        let same = resize_bicubic(&rgb, 32, 32);
        assert_eq!(same, rgb);
    }

    #[test]
    fn resize_keeps_a_flat_colour_flat() {
        // Every tap set sums to 1 and the kernel is clamped, so a constant
        // image is a constant image whatever the scale.
        let rgb = Rgb::new(96, 64, vec![180u8; 96 * 64 * 3]).expect("buffer size");
        let moved = resize_bicubic(&rgb, 48, 32);
        assert!(moved.pixels.iter().all(|&p| p == 180), "flat colour moved");
    }
}
