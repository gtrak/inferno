//! The production safetensors reader (issue I-038).
//!
//! This is the parse the load pipeline runs on the real 132 GB checkpoint: the
//! header's length prefix, its JSON document, and the proof that the data
//! section is tiled exactly once. It moved here from
//! `core/src/weights/safetensors.zig` together with its refusal tests, because
//! loading is integration work and Rust is where the mappings live. Zig keeps a
//! reader for the tiny fixture and the quantisation goldens — a *different*
//! artifact, so this is a split by artifact and not two parsers doing one job.
//!
//! The refusals below are the ones that corrupt a load **silently** if they are
//! missed, so they are the point of the module rather than an afterthought:
//! overlapping offsets, trailing bytes, a header length past the end of the
//! file, a shape that contradicts the byte length, an unsupported dtype, a
//! rank-six shape, and a partially downloaded shard that must still present a
//! complete header (the one case where a short file is legal).
//!
//! The parser never touches a mapping: it is handed bytes and a file length,
//! which is what lets the refusal suite run on synthetic images and lets the
//! pipeline decide how the bytes arrive.

use std::fmt;
use std::io;
use std::path::Path;

use serde_json::Value;

/// Deepest tensor rank the checkpoint uses: the vision tower's patch embedding
/// is rank 5, and the deepest text tensor is the rank 3 `conv1d`.
pub const RANK_MAX: usize = 5;

/// The largest real header is 5.3 MiB; anything near this bound is corrupt.
pub const HEADER_BYTES_MAX: u64 = 1 << 26;

/// Bytes of the leading little-endian header length.
pub const LENGTH_PREFIX_BYTES: u64 = 8;

/// Key of the optional free-form metadata object.
pub const METADATA_KEY: &str = "__metadata__";

/// Element formats that actually occur; anything else is rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F32,
    F8E4M3,
    U8,
    I64,
}

impl Dtype {
    /// Bytes per element. The 4-bit expert weights are stored as `u8` pairs,
    /// never as nibbles, so this is also the packed byte size.
    pub fn element_bytes(self) -> u64 {
        match self {
            Dtype::Bf16 => 2,
            Dtype::F32 => 4,
            Dtype::F8E4M3 => 1,
            Dtype::U8 => 1,
            Dtype::I64 => 8,
        }
    }

    /// Maps the checkpoint's dtype tag onto `Dtype`; unknown tags are fatal.
    pub fn from_name(name: &str) -> Result<Dtype, ParseError> {
        match name {
            "BF16" => Ok(Dtype::Bf16),
            "F32" => Ok(Dtype::F32),
            "F8_E4M3" => Ok(Dtype::F8E4M3),
            "U8" => Ok(Dtype::U8),
            "I64" => Ok(Dtype::I64),
            other => Err(ParseError::UnsupportedDtype(other.to_owned())),
        }
    }
}

/// Tensor extents, at most [`RANK_MAX`] of them. A scalar has rank zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dims {
    values: [u32; RANK_MAX],
    rank: usize,
}

impl Dims {
    /// Builds extents from the header's `shape` array.
    pub fn new(values: &[u32]) -> Result<Dims, ParseError> {
        if values.len() > RANK_MAX {
            return Err(ParseError::RankTooDeep { rank: values.len() });
        }
        if values.contains(&0) {
            return Err(ParseError::MalformedHeader(
                "a zero extent is not a shape".to_owned(),
            ));
        }
        let mut dims = Dims {
            values: [0; RANK_MAX],
            rank: values.len(),
        };
        dims.values[..values.len()].copy_from_slice(values);
        Ok(dims)
    }

    /// The extents, most significant first.
    pub fn values(&self) -> &[u32] {
        &self.values[..self.rank]
    }

    /// Number of extents; a scalar has rank zero.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Product of the extents; a rank zero tensor holds exactly one element.
    pub fn element_count(&self) -> u64 {
        self.values()
            .iter()
            .fold(1u64, |total, extent| total * u64::from(*extent))
    }

    /// Rows of a row-major tensor: the leading extent, or one for a scalar.
    ///
    /// Every rank's shard is a contiguous run of rows, because a safetensors
    /// tensor is row-major and a row range is therefore a byte range.
    pub fn rows(&self) -> u64 {
        if self.rank == 0 {
            1
        } else {
            u64::from(self.values[0])
        }
    }
}

/// One tensor as the header describes it, with no bytes attached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dtype: Dtype,
    pub dims: Dims,
    /// Absolute byte offset of the first element inside its file.
    pub file_offset: u64,
    pub byte_len: u64,
}

impl Tensor {
    /// Bytes one row occupies. A rank-0 tensor is one row.
    pub fn row_bytes(&self) -> u64 {
        self.byte_len / self.dims.rows()
    }

    /// True when `offset..offset + length` lies inside this tensor.
    pub fn contains(&self, offset: u64, length: u64) -> bool {
        offset >= self.file_offset && offset + length <= self.file_offset + self.byte_len
    }
}

/// Parsed header: the tensors it describes and where its data section ends.
///
/// `tensors` is sorted by `file_offset`, i.e. in data-section order.
#[derive(Debug, Clone)]
pub struct Header {
    pub tensors: Vec<Tensor>,
    pub has_metadata: bool,
    /// One past the last tensor byte, according to the header.
    pub data_end: u64,
}

impl Header {
    /// False while the file is still being written: a partially downloaded
    /// shard has a complete header and an incomplete data section, and that is
    /// the only situation where `data_end` may exceed the file.
    pub fn data_complete(&self, file_len: u64) -> bool {
        self.data_end <= file_len
    }

    /// The tensor containing `offset..offset + length`, if any.
    pub fn tensor_containing(&self, offset: u64, length: u64) -> Option<&Tensor> {
        let after = self
            .tensors
            .partition_point(|tensor| tensor.file_offset <= offset);
        if after == 0 {
            return None;
        }
        let candidate = &self.tensors[after - 1];
        if candidate.contains(offset, length) {
            Some(candidate)
        } else {
            None
        }
    }
}

/// Why a header was refused.
#[derive(Debug)]
pub enum ParseError {
    /// The file is too short to hold even the length prefix.
    FileTooShort { file_len: u64 },
    /// The length prefix says zero.
    EmptyHeader,
    /// The length prefix is past any plausible header.
    HeaderTooLong { declared: u64 },
    /// The header length is past the end of what is on disk.
    TruncatedHeader { declared: u64, available: u64 },
    /// The header is not a JSON object of tensor entries.
    MalformedHeader(String),
    /// A dtype this engine does not load.
    UnsupportedDtype(String),
    /// `shape` and `data_offsets` disagree about the element count.
    ElementCountMismatch {
        name: String,
        byte_len: u64,
        elements: u64,
        dtype: Dtype,
    },
    /// The data section is not tiled exactly once: two tensors overlap, or one
    /// starts where the previous did not end.
    OverlappingOffsets {
        name: String,
        starts_at: u64,
        expected: u64,
    },
    /// Bytes after the last tensor that no entry accounts for.
    TrailingBytes { unused: u64 },
    /// A shape deeper than this engine ever loads.
    RankTooDeep { rank: usize },
}

impl fmt::Display for ParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseError::FileTooShort { file_len } => {
                write!(formatter, "file is {file_len} B, too short for a header")
            }
            ParseError::EmptyHeader => write!(formatter, "the header length is zero"),
            ParseError::HeaderTooLong { declared } => {
                write!(formatter, "the header declares {declared} B")
            }
            ParseError::TruncatedHeader {
                declared,
                available,
            } => write!(
                formatter,
                "the header declares {declared} B but only {available} B are on disk"
            ),
            ParseError::MalformedHeader(what) => write!(formatter, "malformed header: {what}"),
            ParseError::UnsupportedDtype(name) => write!(formatter, "unsupported dtype {name}"),
            ParseError::ElementCountMismatch {
                name,
                byte_len,
                elements,
                dtype,
            } => write!(
                formatter,
                "{name}: {byte_len} B for {elements} {dtype:?} elements"
            ),
            ParseError::OverlappingOffsets {
                name,
                starts_at,
                expected,
            } => write!(
                formatter,
                "{name} starts at {starts_at}, expected {expected}: the data section is not tiled once"
            ),
            ParseError::TrailingBytes { unused } => {
                write!(formatter, "{unused} B after the last tensor")
            }
            ParseError::RankTooDeep { rank } => {
                write!(formatter, "rank {rank} is deeper than {RANK_MAX}")
            }
        }
    }
}

impl std::error::Error for ParseError {}

/// Reading a header off disk failed.
#[derive(Debug)]
pub enum ReadError {
    Io(io::Error),
    Parse(ParseError),
}

impl fmt::Display for ReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::Io(error) => write!(formatter, "{error}"),
            ReadError::Parse(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for ReadError {}

impl From<io::Error> for ReadError {
    fn from(error: io::Error) -> ReadError {
        ReadError::Io(error)
    }
}

impl From<ParseError> for ReadError {
    fn from(error: ParseError) -> ReadError {
        ReadError::Parse(error)
    }
}

/// One file's header, read off disk.
#[derive(Debug, Clone)]
pub struct ParsedFile {
    /// Size of the file on disk.
    pub file_len: u64,
    /// Length of the JSON header, excluding its 8 byte prefix.
    pub header_len: u64,
    /// Offset of the first tensor byte: the prefix plus the header.
    pub data_start: u64,
    pub header: Header,
}

/// Reads the leading little-endian `u64` header length.
///
/// `available` is how many bytes of the file exist, which is what makes a
/// truncated header a refusal rather than a read past the end.
pub fn read_header_length(prefix: &[u8], available: u64) -> Result<u64, ParseError> {
    let file_len = available;
    if file_len < LENGTH_PREFIX_BYTES || prefix.len() < LENGTH_PREFIX_BYTES as usize {
        return Err(ParseError::FileTooShort { file_len });
    }
    let mut bytes = [0u8; LENGTH_PREFIX_BYTES as usize];
    bytes.copy_from_slice(&prefix[..LENGTH_PREFIX_BYTES as usize]);
    let declared = u64::from_le_bytes(bytes);
    if declared == 0 {
        return Err(ParseError::EmptyHeader);
    }
    if declared > HEADER_BYTES_MAX {
        return Err(ParseError::HeaderTooLong { declared });
    }
    if LENGTH_PREFIX_BYTES + declared > file_len {
        return Err(ParseError::TruncatedHeader {
            declared,
            available: file_len,
        });
    }
    Ok(declared)
}

/// Parses one header and proves its data section is tiled exactly once.
///
/// `data_start` is the first tensor byte (`LENGTH_PREFIX_BYTES + header_len`)
/// and `file_len` is the size of the whole file, which is what separates a
/// trailing-garbage file from a shard that is still downloading.
pub fn parse_header(header: &[u8], data_start: u64, file_len: u64) -> Result<Header, ParseError> {
    let document: Value = serde_json::from_slice(header)
        .map_err(|error| ParseError::MalformedHeader(format!("the header is not JSON: {error}")))?;
    let object = document
        .as_object()
        .ok_or_else(|| ParseError::MalformedHeader("the header is not an object".to_owned()))?;

    let mut tensors = Vec::with_capacity(object.len());
    let mut has_metadata = false;
    for (name, value) in object {
        if name == METADATA_KEY {
            has_metadata = is_metadata_object(value)?;
        } else {
            tensors.push(parse_tensor(name, value, data_start)?);
        }
    }
    if tensors.is_empty() {
        return Err(ParseError::EmptyHeader);
    }
    let data_end = validate_placement(&mut tensors, data_start, file_len)?;
    // Sorted by where the bytes live, which is the order the data section has
    // and the order a lookup by offset needs. Two thousand tensors a file make
    // the linear scan this replaces cost minutes over 175 000 extents.
    tensors.sort_by_key(|tensor| tensor.file_offset);
    Ok(Header {
        tensors,
        has_metadata,
        data_end,
    })
}

/// Metadata only has to be an object of strings; its contents are unused.
fn is_metadata_object(value: &Value) -> Result<bool, ParseError> {
    let object = value
        .as_object()
        .ok_or_else(|| ParseError::MalformedHeader("__metadata__ is not an object".to_owned()))?;
    for entry in object.values() {
        if !entry.is_string() {
            return Err(ParseError::MalformedHeader(
                "__metadata__ holds a non-string value".to_owned(),
            ));
        }
    }
    Ok(true)
}

/// Reads one `{dtype, shape, data_offsets}` object.
///
/// The header's offsets are relative to the first tensor byte, so `data_start`
/// turns them into file offsets.
fn parse_tensor(name: &str, value: &Value, data_start: u64) -> Result<Tensor, ParseError> {
    let object = value
        .as_object()
        .ok_or_else(|| ParseError::MalformedHeader(format!("{name} is not an object")))?;
    let dtype_field = object
        .get("dtype")
        .ok_or_else(|| ParseError::MalformedHeader(format!("{name} has no dtype")))?;
    let shape_field = object
        .get("shape")
        .ok_or_else(|| ParseError::MalformedHeader(format!("{name} has no shape")))?;
    let offsets_field = object
        .get("data_offsets")
        .ok_or_else(|| ParseError::MalformedHeader(format!("{name} has no data_offsets")))?;

    let dtype_name = dtype_field
        .as_str()
        .ok_or_else(|| ParseError::MalformedHeader(format!("{name}: dtype is not a string")))?;
    let dtype = Dtype::from_name(dtype_name)?;
    let dims = parse_dims(name, shape_field)?;
    let (start, end) = parse_offsets(name, offsets_field)?;
    let byte_len = end - start;

    let elements = dims.element_count();
    if byte_len != elements * dtype.element_bytes() {
        return Err(ParseError::ElementCountMismatch {
            name: name.to_owned(),
            byte_len,
            elements,
            dtype,
        });
    }
    Ok(Tensor {
        name: name.to_owned(),
        dtype,
        dims,
        file_offset: data_start + start,
        byte_len,
    })
}

/// Reads the `shape` array into fixed extents; rank zero is a scalar.
fn parse_dims(name: &str, shape_field: &Value) -> Result<Dims, ParseError> {
    let items = shape_field
        .as_array()
        .ok_or_else(|| ParseError::MalformedHeader(format!("{name}: shape is not an array")))?;
    let mut values = Vec::with_capacity(items.len());
    for item in items {
        let extent = item.as_u64().ok_or_else(|| {
            ParseError::MalformedHeader(format!("{name}: shape holds a non-integer"))
        })?;
        let extent = u32::try_from(extent).map_err(|_| {
            ParseError::MalformedHeader(format!("{name}: extent {extent} is too large"))
        })?;
        values.push(extent);
    }
    Dims::new(&values)
}

/// Reads `data_offsets`, which must be two ascending non-negative integers.
fn parse_offsets(name: &str, offsets_field: &Value) -> Result<(u64, u64), ParseError> {
    let items = offsets_field.as_array().ok_or_else(|| {
        ParseError::MalformedHeader(format!("{name}: data_offsets is not an array"))
    })?;
    if items.len() != 2 {
        return Err(ParseError::MalformedHeader(format!(
            "{name}: data_offsets has {} entries",
            items.len()
        )));
    }
    let start = items[0].as_u64().ok_or_else(|| {
        ParseError::MalformedHeader(format!("{name}: data_offsets[0] is not an integer"))
    })?;
    let end = items[1].as_u64().ok_or_else(|| {
        ParseError::MalformedHeader(format!("{name}: data_offsets[1] is not an integer"))
    })?;
    if end <= start {
        return Err(ParseError::MalformedHeader(format!(
            "{name}: data_offsets [{start}, {end}] is not ascending"
        )));
    }
    Ok((start, end))
}

/// Proves the data section is tiled exactly once, and returns its end.
///
/// The data section starts right after the header, so the first tensor must
/// start there and every tensor must begin where the previous one ended.
fn validate_placement(
    tensors: &mut [Tensor],
    data_start: u64,
    file_len: u64,
) -> Result<u64, ParseError> {
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|index| tensors[*index].file_offset);

    let mut cursor = data_start;
    for index in order {
        let tensor = &tensors[index];
        if tensor.file_offset != cursor {
            return Err(ParseError::OverlappingOffsets {
                name: tensor.name.clone(),
                starts_at: tensor.file_offset,
                expected: cursor,
            });
        }
        cursor += tensor.byte_len;
    }
    if cursor < file_len {
        return Err(ParseError::TrailingBytes {
            unused: file_len - cursor,
        });
    }
    Ok(cursor)
}

/// Reads one file's header, without mapping its data section.
///
/// Only the prefix and the header are read, so this costs a few KiB per file
/// and never touches the checkpoint's payload.
pub fn read_file(path: &Path) -> Result<ParsedFile, ReadError> {
    use std::io::{Read, Seek, SeekFrom};

    let mut file = std::fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < LENGTH_PREFIX_BYTES {
        return Err(ReadError::Parse(ParseError::FileTooShort { file_len }));
    }
    let mut prefix = [0u8; LENGTH_PREFIX_BYTES as usize];
    file.read_exact(&mut prefix)?;
    let header_len = read_header_length(&prefix, file_len)?;
    let mut header = vec![0u8; header_len as usize];
    file.seek(SeekFrom::Start(LENGTH_PREFIX_BYTES))?;
    file.read_exact(&mut header)?;

    let data_start = LENGTH_PREFIX_BYTES + header_len;
    let header = parse_header(&header, data_start, file_len)?;
    Ok(ParsedFile {
        file_len,
        header_len,
        data_start,
        header,
    })
}

// --- refusals ---------------------------------------------------------------
//
// The suite below is the production parser's own specification, translated from
// `core/src/weights/safetensors.zig` with its cases intact. Each one names a
// malformed checkpoint that would otherwise load silently and produce wrong
// numbers rather than an error.

#[cfg(test)]
mod tests {
    use super::*;

    /// One tensor of a synthetic file.
    struct Spec {
        name: &'static str,
        dtype: &'static str,
        shape: &'static [u32],
        byte_len: u64,
    }

    /// Builds a whole safetensors image around `header_text` and zeros.
    fn compose_image(header_text: &str, payload_bytes: u64) -> Vec<u8> {
        let mut image = Vec::with_capacity(
            (LENGTH_PREFIX_BYTES + header_text.len() as u64 + payload_bytes) as usize,
        );
        image.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
        image.extend_from_slice(header_text.as_bytes());
        image.resize(image.len() + payload_bytes as usize, 0);
        image
    }

    /// Builds a file whose tensors carry a recognizable per-tensor payload.
    fn compose_file(specs: &[Spec], metadata_json: &str) -> Vec<u8> {
        let mut header = String::from("{");
        let mut payload_bytes = 0u64;
        for (index, spec) in specs.iter().enumerate() {
            if index > 0 {
                header.push(',');
            }
            let shape: Vec<String> = spec.shape.iter().map(u32::to_string).collect();
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                spec.name,
                spec.dtype,
                shape.join(","),
                payload_bytes,
                payload_bytes + spec.byte_len
            ));
            payload_bytes += spec.byte_len;
        }
        if !metadata_json.is_empty() {
            header.push(',');
            header.push_str(&format!("\"{METADATA_KEY}\":{metadata_json}"));
        }
        header.push('}');
        compose_image(&header, payload_bytes)
    }

    /// Parses a whole image the way the pipeline does.
    fn parse_image(image: &[u8]) -> Result<ParsedFile, ParseError> {
        let header_len = read_header_length(image, image.len() as u64)?;
        let data_start = LENGTH_PREFIX_BYTES + header_len;
        let header = parse_header(
            &image[LENGTH_PREFIX_BYTES as usize..data_start as usize],
            data_start,
            image.len() as u64,
        )?;
        Ok(ParsedFile {
            file_len: image.len() as u64,
            header_len,
            data_start,
            header,
        })
    }

    #[test]
    fn a_two_tensor_file_maps_both_tensors() {
        let specs = [
            Spec {
                name: "weight",
                dtype: "BF16",
                shape: &[2, 3],
                byte_len: 12,
            },
            Spec {
                name: "scale_2",
                dtype: "F32",
                shape: &[],
                byte_len: 4,
            },
        ];
        let image = compose_file(&specs, "");
        let parsed = parse_image(&image).expect("a well formed file parses");
        assert_eq!(2, parsed.header.tensors.len());
        assert!(!parsed.header.has_metadata);
        let mut tensors = parsed.header.tensors.clone();
        tensors.sort_by(|left, right| left.name.cmp(&right.name));
        assert_eq!("scale_2", tensors[0].name);
        assert_eq!(4, tensors[0].byte_len);
        assert_eq!(1, tensors[0].dims.element_count());
        assert_eq!(1, tensors[0].dims.rows());
        assert_eq!("weight", tensors[1].name);
        assert_eq!(Dtype::Bf16, tensors[1].dtype);
        assert_eq!(&[2, 3], tensors[1].dims.values());
        assert_eq!(6, tensors[1].dims.element_count());
        assert_eq!(6, tensors[1].row_bytes());
        assert_eq!(image.len() as u64, parsed.header.data_end);
        assert!(parsed.header.data_complete(parsed.file_len));
    }

    #[test]
    fn a_metadata_object_is_not_a_tensor() {
        let specs = [Spec {
            name: "weight",
            dtype: "F32",
            shape: &[2],
            byte_len: 8,
        }];
        let image = compose_file(&specs, "{\"format\":\"pt\"}");
        let parsed = parse_image(&image).expect("metadata is not a tensor");
        assert!(parsed.header.has_metadata);
        assert_eq!(1, parsed.header.tensors.len());
    }

    #[test]
    fn an_unsupported_dtype_is_a_hard_error() {
        let specs = [Spec {
            name: "weight",
            dtype: "F16",
            shape: &[2],
            byte_len: 4,
        }];
        let image = compose_file(&specs, "");
        match parse_image(&image) {
            Err(ParseError::UnsupportedDtype(name)) => assert_eq!("F16", name),
            other => panic!("F16 must be refused, got {other:?}"),
        }
    }

    #[test]
    fn a_shape_that_contradicts_the_byte_length_is_rejected() {
        let specs = [Spec {
            name: "weight",
            dtype: "BF16",
            shape: &[2, 3],
            byte_len: 11,
        }];
        let image = compose_file(&specs, "");
        match parse_image(&image) {
            Err(ParseError::ElementCountMismatch {
                byte_len, elements, ..
            }) => {
                assert_eq!(11, byte_len);
                assert_eq!(6, elements);
            }
            other => panic!("11 B for 6 bf16 elements must be refused, got {other:?}"),
        }
    }

    #[test]
    fn overlapping_data_offsets_are_rejected() {
        let header_text = "{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\
             \"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[2,6]}}";
        let image = compose_image(header_text, 16);
        match parse_image(&image) {
            Err(ParseError::OverlappingOffsets {
                name,
                starts_at,
                expected,
            }) => {
                assert_eq!("b", name);
                // `b` begins two bytes before the end of `a`.
                assert_eq!(expected, starts_at + 2);
            }
            other => panic!("overlapping extents must be refused, got {other:?}"),
        }
    }

    #[test]
    fn a_shard_that_is_still_downloading_keeps_a_complete_header() {
        let specs = [
            Spec {
                name: "a",
                dtype: "U8",
                shape: &[16],
                byte_len: 16,
            },
            Spec {
                name: "b",
                dtype: "U8",
                shape: &[16],
                byte_len: 16,
            },
        ];
        let image = compose_file(&specs, "");
        // The last four bytes of `b` have not arrived yet.
        let partial = &image[..image.len() - 4];
        let parsed = parse_image(partial).expect("a short payload is not a bad header");
        assert_eq!(2, parsed.header.tensors.len());
        assert_eq!(image.len() as u64, parsed.header.data_end);
        assert!(!parsed.header.data_complete(parsed.file_len));
        assert_eq!(partial.len() as u64, parsed.file_len);
    }

    #[test]
    fn trailing_bytes_after_the_last_tensor_are_rejected() {
        let specs = [Spec {
            name: "a",
            dtype: "U8",
            shape: &[4],
            byte_len: 4,
        }];
        let mut image = compose_file(&specs, "");
        image.push(0);
        match parse_image(&image) {
            Err(ParseError::TrailingBytes { unused }) => assert_eq!(1, unused),
            other => panic!("a trailing byte must be refused, got {other:?}"),
        }
    }

    #[test]
    fn a_header_length_past_the_end_of_the_file_is_rejected() {
        let mut image = vec![0u8; 16];
        image[..8].copy_from_slice(&4096u64.to_le_bytes());
        match read_header_length(&image, image.len() as u64) {
            Err(ParseError::TruncatedHeader {
                declared,
                available,
            }) => {
                assert_eq!(4096, declared);
                assert_eq!(16, available);
            }
            other => panic!("a header past EOF must be refused, got {other:?}"),
        }
    }

    #[test]
    fn a_rank_six_shape_is_rejected() {
        let specs = [Spec {
            name: "deep",
            dtype: "U8",
            shape: &[1, 1, 1, 1, 1, 4],
            byte_len: 4,
        }];
        let image = compose_file(&specs, "");
        match parse_image(&image) {
            Err(ParseError::RankTooDeep { rank }) => assert_eq!(6, rank),
            other => panic!("a rank six shape must be refused, got {other:?}"),
        }
    }
}
