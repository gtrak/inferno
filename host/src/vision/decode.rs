//! Image bytes to RGB8: the decode step in front of the preprocessor.
//!
//! JPEG and PNG only — the two formats the `image` crate is built with here
//! (`default-features = false, features = ["jpeg", "png"]`): a vision path that
//! pulls in every decoder is a dependency graph nobody asked for. The
//! `data:` URL form is OpenAI's `image_url.url` encoding.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;

use crate::vision::VisionError;
use crate::vision::preprocess::Rgb;

/// Decodes a JPEG or PNG from memory to RGB8 (alpha dropped, grey widened).
pub fn decode(bytes: &[u8]) -> Result<Rgb, VisionError> {
    if bytes.is_empty() {
        return Err(VisionError::Image("empty image".to_owned()));
    }
    let decoded =
        image::load_from_memory(bytes).map_err(|error| VisionError::Image(format!("{error}")))?;
    let rgb = decoded.to_rgb8();
    Rgb::new(rgb.width(), rgb.height(), rgb.into_raw())
}

/// Splits a `data:<mime>;base64,<payload>` URL into its payload bytes.
///
/// Whitespace inside the payload (line-wrapped base64 from some clients) is
/// dropped before decoding; anything that is not a base64 `data:` URL is
/// refused by name rather than passed to the image decoder as garbage.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>, VisionError> {
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| VisionError::DataUrl("the URL is not a data: URL".to_owned()))?;
    let (header, payload) = rest.split_once(',').ok_or_else(|| {
        VisionError::DataUrl("a data: URL has no ',' between header and payload".to_owned())
    })?;
    if !header.ends_with(";base64") {
        return Err(VisionError::DataUrl(format!(
            "data: URL header '{header}' is not base64"
        )));
    }
    let clean: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
    STANDARD
        .decode(clean.as_bytes())
        .map_err(|error| VisionError::DataUrl(format!("base64 payload: {error}")))
}

/// A `data:` URL (or, later, a path under an allowed root) to RGB8.
pub fn decode_url(url: &str) -> Result<Rgb, VisionError> {
    decode(&decode_data_url(url)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 1x1 PNG, hand-built (the smallest file `image` accepts).
    const ONE_PIXEL_PNG: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8,
        0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];

    #[test]
    fn a_png_decodes_to_rgb8() {
        let rgb = decode(ONE_PIXEL_PNG).expect("the fixture PNG decodes");
        assert_eq!((rgb.width, rgb.height), (1, 1));
        assert_eq!(rgb.pixels.len(), 3);
    }

    #[test]
    fn garbage_is_an_image_error_not_a_panic() {
        let refused = decode(b"not an image at all");
        assert!(matches!(refused, Err(VisionError::Image(_))), "{refused:?}");
    }

    #[test]
    fn a_data_url_round_trips_and_wrapped_whitespace_is_ignored() {
        let url = format!("data:image/png;base64,{}", STANDARD.encode(ONE_PIXEL_PNG));
        assert_eq!(decode_data_url(&url).expect("decodes"), ONE_PIXEL_PNG);
        // Line-wrapped payload (a client that emits 76-column base64).
        let encoded = STANDARD.encode(ONE_PIXEL_PNG);
        let wrapped: String = encoded
            .as_bytes()
            .chunks(16)
            .map(|chunk| format!("{}\n", std::str::from_utf8(chunk).expect("ascii")))
            .collect();
        let wrapped_url = format!("data:image/png;base64,{wrapped}");
        assert_eq!(
            decode_data_url(&wrapped_url).expect("decodes"),
            ONE_PIXEL_PNG
        );
    }

    #[test]
    fn a_non_data_url_or_non_base64_header_is_refused_by_name() {
        let plain = decode_data_url("https://example.com/a.png");
        assert!(matches!(plain, Err(VisionError::DataUrl(_))), "{plain:?}");
        let utf8 = decode_data_url("data:image/png,rawbytes");
        assert!(matches!(utf8, Err(VisionError::DataUrl(_))), "{utf8:?}");
    }
}
