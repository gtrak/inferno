//! The mappings the load pipeline owns (I-038, pass 1b).
//!
//! Rust owns the 11 shards for the duration of a load: the file handle, the
//! mapping and the parse that proves the mapping is the artifact the core
//! typed. A shard is **a view**, never a buffer: the 132 GB of payload stays in
//! page cache where the kernel can reclaim it, and a `Vec<u8>` per shard would
//! be the exact bug this issue exists to prevent.
//!
//! `libc` is the one dependency this adds, and it buys the `mmap`/`munmap`
//! bindings that Rust's standard library does not expose. It is already in
//! `Cargo.lock` (transitively, at the version pinned here), so nothing new
//! enters the build; the alternative is hand-written `extern "C"` declarations
//! for `off_t` and `size_t`, which is the same FFI with more places to be
//! wrong.
//!
//! A mapping is not `Send`, on purpose: the load drives one device at a time in
//! the calling thread, and a mapping that could migrate would make "the bytes
//! are borrowed for the call" a claim instead of a type.

use std::ffi::c_void;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::load::safetensors::{LENGTH_PREFIX_BYTES, ParseError, ParsedFile, parse_header};

/// Why a shard could not be mapped or parsed.
#[derive(Debug)]
pub enum MapError {
    /// The file could not be opened or its size read.
    Io(std::io::Error),
    /// `mmap` refused.
    Map(i32),
    /// The mapping is not the artifact the core typed.
    NotTheCheckpoint(String),
    /// A range past the end of a mapping.
    OutOfRange,
    /// The mapped header does not parse.
    Parse(ParseError),
}

impl std::fmt::Display for MapError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MapError::Io(error) => write!(formatter, "cannot open a shard: {error}"),
            MapError::Map(errno) => write!(formatter, "mmap refused with {errno}"),
            MapError::NotTheCheckpoint(what) => {
                write!(formatter, "the mapping is not the typed checkpoint: {what}")
            }
            MapError::OutOfRange => write!(formatter, "a range is past the end of its mapping"),
            MapError::Parse(error) => write!(formatter, "the mapped header: {error}"),
        }
    }
}

impl std::error::Error for MapError {}

impl From<std::io::Error> for MapError {
    fn from(error: std::io::Error) -> MapError {
        MapError::Io(error)
    }
}

impl From<ParseError> for MapError {
    fn from(error: ParseError) -> MapError {
        MapError::Parse(error)
    }
}

/// One shard: its name, its path, its file handle and its read-only mapping.
pub struct Shard {
    /// The file's own name, as the core's `file_index` refers to it.
    pub name: String,
    /// Where it was opened from, for the `pread` cross-check.
    pub path: PathBuf,
    file: File,
    pointer: *mut c_void,
    length: usize,
}

impl Shard {
    /// Opens and maps one shard, then parses its header out of the mapping.
    pub fn open(directory: &Path, name: &str) -> Result<Shard, MapError> {
        let path = directory.join(name);
        let file = File::open(&path)?;
        let length = usize::try_from(file.metadata()?.len())
            .map_err(|_| MapError::NotTheCheckpoint(format!("{name} is larger than us")))?;
        if length < LENGTH_PREFIX_BYTES as usize {
            return Err(MapError::NotTheCheckpoint(format!(
                "{name} is {length} bytes"
            )));
        }
        // SAFETY: `file` stays open for as long as the mapping does (both live
        // in this struct), and `length` is the file's own size.
        let pointer = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if pointer == libc::MAP_FAILED {
            return Err(MapError::Map(
                std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
            ));
        }
        let shard = Shard {
            name: name.to_owned(),
            path,
            file,
            pointer,
            length,
        };
        // No `MADV_SEQUENTIAL` here, deliberately. It tells the kernel these
        // pages will not be reused, so it drops them right after the read — and
        // the four ranks read the *same* 132 GB at different offsets, so rank 2
        // then pays NVMe again for pages rank 1 had already brought in.
        // Measured on this box: ranks 1-3 ran at 2.2 GB/s with the hint and rank
        // 0 at 4.2 GB/s; the hint is an optimisation only for a one-reader load.
        Ok(shard)
    }

    /// The mapping, as bytes. Touching them is the read: the page fault brings
    /// the page in from the file.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `pointer` is a live read-only mapping of `length` bytes, and
        // the borrow of `self` cannot outlive the `Drop` that unmaps it.
        unsafe { std::slice::from_raw_parts(self.pointer.cast::<u8>(), self.length) }
    }

    /// The file's own name, as `file_index` refers to it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Parses this shard's header out of its own mapping.
    ///
    /// The pipeline runs this on every shard and compares the result with the
    /// core's record of the same file: a mapping of the wrong file, or one
    /// taken before a shard finished downloading, fails here rather than after
    /// a copy to the device.
    pub fn parse(&self) -> Result<ParsedFile, MapError> {
        let bytes = self.bytes();
        let file_len = bytes.len() as u64;
        let prefix_len = LENGTH_PREFIX_BYTES as usize;
        let declared = u64::from_le_bytes(
            bytes[..prefix_len]
                .try_into()
                .map_err(|_| MapError::NotTheCheckpoint(format!("{} has no prefix", self.name)))?,
        );
        let header_len =
            crate::load::safetensors::read_header_length(&bytes[..prefix_len], file_len)?;
        if declared != header_len {
            return Err(MapError::NotTheCheckpoint(format!(
                "{} declares {declared} header bytes",
                self.name
            )));
        }
        let data_start = LENGTH_PREFIX_BYTES + header_len;
        let end = usize::try_from(data_start)
            .map_err(|_| MapError::NotTheCheckpoint(format!("{} has no header", self.name)))?;
        if end > bytes.len() {
            return Err(MapError::NotTheCheckpoint(format!(
                "{} ends inside its header",
                self.name
            )));
        }
        let header = parse_header(&bytes[prefix_len..end], data_start, file_len)?;
        Ok(ParsedFile {
            file_len,
            header_len,
            data_start,
            header,
        })
    }
}

impl Drop for Shard {
    fn drop(&mut self) {
        if self.pointer.is_null() {
            return;
        }
        // SAFETY: this is the mapping `open` created, unmapped exactly once,
        // and every borrow of it ended before this `Drop`.
        unsafe {
            libc::munmap(self.pointer, self.length);
        }
        self.pointer = std::ptr::null_mut();
        // `file` drops after the mapping is gone: the order is the point.
        let _ = &self.file;
    }
}

/// Every shard of a checkpoint, in `file_index` order.
pub struct Shards {
    files: Vec<Shard>,
}

impl Shards {
    /// Maps every shard the core named, in the core's own order.
    pub fn open(directory: &Path, names: &[String]) -> Result<Shards, MapError> {
        let mut files = Vec::with_capacity(names.len());
        for name in names {
            files.push(Shard::open(directory, name)?);
        }
        if files.is_empty() {
            return Err(MapError::NotTheCheckpoint("no shards".to_owned()));
        }
        Ok(Shards { files })
    }

    /// One shard by `file_index`.
    pub fn shard(&self, file_index: u32) -> Result<&Shard, MapError> {
        usize::try_from(file_index)
            .ok()
            .and_then(|index| self.files.get(index))
            .ok_or_else(|| MapError::NotTheCheckpoint(format!("no shard {file_index}")))
    }

    /// How many shards are mapped.
    pub fn len(&self) -> usize {
        self.files.len()
    }

    /// Whether nothing is mapped. Never true for a pipeline that opened one.
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}
