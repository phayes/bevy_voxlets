//! Read a voxel asset one level of detail (mip) at a time. Display the coarsest
//! mip while finer detail loads. This requires an experimental `.voxstream` file
//! instead of a standard `.voxlets` file.
//!
//! Read [`HEADER_BYTES`] first. [`head_len`] tells you how much of the file to fetch
//! for the directory and fallback together. The directory lists levels from finest to
//! coarsest. The data follows in reverse order so the fallback comes first.
//!
//! Each level contains a GPU-ready field split into independently readable chunks.
//! Offsets are relative to the start of that field. Each finer level also has a
//! separate chunk describing where its coarser neighbour can replace it.
//!
//! Checksums detect accidental damage to stored bytes before decompression. They do
//! not authenticate the file. Supply your own compression callbacks or enable the
//! `zstd` feature for the built-in encoder and decoder.
use super::{
    Error, Fit, Grid, MAX_LEVELS, Result, Voxels, cells_in, cluster_grid,
    encoding::{CONSTANT, Encoding, GROUPS, HALF, NORMALS, Profile},
};
use glam::{UVec3, Vec3};
use std::{
    io::{Read, Seek, SeekFrom, Write},
    ops::Range,
};

const MAGIC: &[u8; 8] = b"VOXSTRM\x01";
/// Number of bytes to read from the start of the file for [`head_len`].
pub const HEADER_BYTES: usize = 48;
const LEVEL_BYTES: usize = 17 * 4;
const CHUNK_BYTES: usize = 6 * 4;
const CRC_AT: usize = 40;
/// Maximum number of chunks per file. This keeps the directory under 1.6 MB.
pub const MAX_CHUNKS: usize = 1 << 16;

// Table k includes the effect of k zero bytes after the input byte.
const CRC_TABLES: [[u32; 256]; 8] = {
    let mut t = [[0; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            bit += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            t[k][i] = t[0][(t[k - 1][i] & 255) as usize] ^ (t[k - 1][i] >> 8);
            i += 1;
        }
        k += 1;
    }
    t
};

/// Compute the same IEEE CRC-32 checksum as ZIP and PNG.
pub fn crc32(bytes: &[u8]) -> u32 {
    let t = &CRC_TABLES;
    let (blocks, tail) = bytes.as_chunks::<8>();
    let mut c = !0u32;
    for b in blocks {
        let [e, f, g, h] = (c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]])).to_le_bytes();
        c = t[7][e as usize]
            ^ t[6][f as usize]
            ^ t[5][g as usize]
            ^ t[4][h as usize]
            ^ t[3][b[4] as usize]
            ^ t[2][b[5] as usize]
            ^ t[1][b[6] as usize]
            ^ t[0][b[7] as usize];
    }
    for &b in tail {
        c = t[0][((c ^ u32::from(b)) & 255) as usize] ^ (c >> 8);
    }
    !c
}

/// Encode and decode individual Zstandard frames. Reuse an encoder or decoder across
/// chunks to avoid allocating a new workspace each time.
#[cfg(feature = "zstd")]
pub mod frames {
    use super::{Error, Result};
    use zstd::{
        bulk,
        zstd_safe::{self, CParameter, DCtx, DParameter, InBuffer, OutBuffer, ResetDirective},
    };

    /// A 22-bit window limit lets the decoder refer back at most 4 MiB.
    const WINDOW_LOG: u32 = 22;

    /// Compress chunks independently with a reusable Zstandard workspace.
    pub struct Encoder(bulk::Compressor<'static>);
    impl Encoder {
        /// Choose a Zstandard compression level. High levels use a smaller history
        /// window to stay within the streaming decoder's 4 MiB limit.
        pub fn new(level: i32) -> Result<Self> {
            let mut context = bulk::Compressor::new(level)?;
            // Keep the smaller default windows through level 16.
            if level > 16 {
                context.set_parameter(CParameter::WindowLog(WINDOW_LOG))?;
            }
            Ok(Self(context))
        }
        /// Return one frame in `Some` or propagate the compression error.
        /// The writer decides whether the frame saves enough space to keep.
        pub fn compress(&mut self, raw: &[u8]) -> Result<Option<Vec<u8>>> {
            Ok(Some(self.0.compress(raw)?))
        }
    }

    // Reject extra frames even when the library could decode them together.
    fn check(frame: &[u8], len: usize) -> Result<()> {
        if zstd_safe::find_frame_compressed_size(frame) != Ok(frame.len())
            || !matches!(zstd_safe::get_frame_content_size(frame),
                Ok(Some(n)) if n == len as u64)
        {
            return Err(Error::Invalid("zstd frame"));
        }
        Ok(())
    }
    fn failed(_: usize) -> Error {
        Error::Invalid("zstd data")
    }

    /// Decode Zstandard chunks one frame at a time, either in full or in pieces.
    pub struct Decoder(DCtx<'static>);
    impl Decoder {
        /// Allocate a decoder. Returns an error if the workspace cannot be
        /// created or the history limit cannot be set.
        pub fn new() -> Result<Self> {
            let mut context =
                DCtx::try_create().ok_or(Error::Invalid("zstd workspace allocation"))?;
            context
                .set_parameter(DParameter::WindowLogMax(WINDOW_LOG))
                .map_err(failed)?;
            Ok(Self(context))
        }
        fn reset(&mut self) -> Result<()> {
            self.0
                .reset(ResetDirective::SessionOnly)
                .map_err(failed)
                .map(drop)
        }
        /// Decode a single frame into `out`, using the output itself as history.
        /// Reject invalid data, trailing bytes and frames that do not declare exactly
        /// `out.len()` bytes. Discard the output on error.
        pub fn decompress(&mut self, frame: &[u8], out: &mut [u8]) -> Result<usize> {
            check(frame, out.len())?;
            self.reset()?;
            self.0.decompress(out, frame).map_err(failed)
        }
        /// Decode one frame in order, calling `sink` with each full scratch buffer
        /// and any final partial buffer. The second argument is the current workspace
        /// size in bytes (see [`Self::heap_bytes`]). The decoder keeps up to 4 MiB of
        /// history, so the destination can be write-only.
        ///
        /// Provide nonempty `scratch` and a frame declaring `len` decoded bytes.
        /// Invalid input or a sink error stops decoding. Earlier calls to `sink` may
        /// already have written data.
        pub fn decompress_parts(
            &mut self,
            frame: &[u8],
            len: usize,
            scratch: &mut [u8],
            mut sink: impl FnMut(&[u8], usize) -> Result<()>,
        ) -> Result<()> {
            check(frame, len)?;
            if scratch.is_empty() {
                return Err(Error::Invalid("zstd scratch"));
            }
            self.reset()?;
            let mut input = InBuffer::around(frame);
            // Zero means the decoder has delivered all output for this frame.
            let mut left = 1;
            let mut rest = len;
            while rest > 0 {
                let room = rest.min(scratch.len());
                let part = &mut scratch[..room];
                let mut out = OutBuffer::around(&mut *part);
                let mut filled = 0;
                while filled < room {
                    let before = input.pos;
                    left = self
                        .0
                        .decompress_stream(&mut out, &mut input)
                        .map_err(failed)?;
                    let stuck = out.pos() == filled && input.pos == before;
                    filled = out.pos();
                    if stuck || (left == 0 && filled < room) {
                        return Err(Error::Invalid("zstd frame ended early"));
                    }
                }
                sink(part, self.0.sizeof())?;
                rest -= room;
            }
            // The checksum or a final empty block can follow the last output byte.
            while left != 0 {
                let before = input.pos;
                let mut extra = [0u8];
                let mut out = OutBuffer::around(&mut extra[..]);
                left = self
                    .0
                    .decompress_stream(&mut out, &mut input)
                    .map_err(failed)?;
                if out.pos() != 0 || (left != 0 && input.pos == before) {
                    return Err(Error::Invalid("zstd frame length"));
                }
            }
            Ok(())
        }
        /// Bytes currently allocated by the decoder, including any history buffer.
        pub fn heap_bytes(&self) -> usize {
            self.0.sizeof()
        }
    }
}

/// How the file stores GPU records. All levels use this layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub encoding: Encoding,
    pub sparse: bool,
}

impl Layout {
    // These numbers are part of the file format and must stay stable.
    pub(crate) fn tag(self) -> u32 {
        let encoding = match self.encoding {
            Encoding::Original => 0,
            Encoding::Lossless => 1,
            Encoding::HalfRate => 2,
            Encoding::Normals8 => 3,
            Encoding::Compact => 4,
        };
        encoding | (u32::from(self.sparse) << 8)
    }
    pub(crate) fn from_tag(tag: u32) -> Result<Self> {
        let encoding = match tag & 255 {
            0 => Encoding::Original,
            1 => Encoding::Lossless,
            2 => Encoding::HalfRate,
            3 => Encoding::Normals8,
            4 => Encoding::Compact,
            _ => return Err(Error::Invalid("stream encoding")),
        };
        let sparse = match tag >> 8 {
            0 => false,
            1 => true,
            _ => return Err(Error::Invalid("stream directory kind")),
        };
        Ok(Self { encoding, sparse })
    }
    fn verbatim(self) -> bool {
        self.encoding == Encoding::Original && !self.sparse
    }
}

/// How a chunk is stored in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Codec {
    /// Copy the stored bytes directly.
    Raw = 0,
    /// Decode this chunk as a single, self-contained Zstandard frame.
    Zstd = 1,
}

/// A byte range you can read and decode without fetching other chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Byte offset from the beginning of the file.
    pub offset: u64,
    /// Number of bytes to read from the file.
    pub stored: u32,
    /// Number of bytes needed for the output buffer.
    pub decoded: u32,
    /// CRC-32 checksum before decompression.
    pub crc: u32,
    pub codec: Codec,
}

impl Chunk {
    /// Reject a wrong byte count or checksum. For raw chunks the stored and decoded
    /// lengths must also agree.
    pub fn verify(&self, stored: &[u8]) -> Result<()> {
        if stored.len() != self.stored as usize
            || (self.codec == Codec::Raw && self.stored != self.decoded)
        {
            return Err(Error::Invalid("chunk length"));
        }
        if crc32(stored) != self.crc {
            return Err(Error::Invalid("chunk checksum"));
        }
        Ok(())
    }
    /// Check the chunk and fill `out`, which must be exactly `decoded` bytes long.
    /// For Zstandard chunks, `decompress` must return the number of bytes written and
    /// reject excess output or trailing input. A length mismatch, failed check or
    /// decoder error can leave incomplete output. Discard it on error.
    pub fn decode_into(
        &self,
        stored: &[u8],
        out: &mut [u8],
        decompress: impl FnOnce(&[u8], &mut [u8]) -> Result<usize>,
    ) -> Result<()> {
        self.verify(stored)?;
        if out.len() != self.decoded as usize {
            return Err(Error::Invalid("chunk length"));
        }
        match self.codec {
            Codec::Raw => out.copy_from_slice(stored),
            Codec::Zstd => {
                if decompress(stored, out)? != self.decoded as usize {
                    return Err(Error::Invalid("chunk decoded length"));
                }
            }
        }
        Ok(())
    }
}

/// Size, shape and location information for one level of detail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelEntry {
    pub grid: Grid,
    pub fit: Fit,
    /// Bounds along the outer faces of occupied cells, or `None` if the level is
    /// empty.
    pub bounds: Option<(Vec3, Vec3)>,
    /// Number of cells that contain voxel data.
    pub occupied: u32,
    /// Bytes needed for the decoded GPU field alone. Cut data is stored separately.
    pub field_bytes: u32,
    field_chunks: u32,
    first_chunk: usize,
}

/// Number of words that [`LevelEntry::to_words`] returns.
pub(crate) const ENTRY_WORDS: usize = 16;

/// Checks that each level has exactly half the resolution of the one before it.
pub(crate) fn check_chain(levels: &[LevelEntry]) -> Result<()> {
    let mut pairs = levels.windows(2);
    if pairs.any(|p| p[1].grid != cluster_grid(p[0].grid) || p[0].fit != p[1].fit) {
        return Err(Error::Invalid("expected aligned 2:1 mip levels"));
    }
    Ok(())
}

impl LevelEntry {
    pub(crate) fn new(
        (grid, fit): (Grid, Fit),
        bounds: Option<(Vec3, Vec3)>,
        occupied: u32,
        field_bytes: u32,
    ) -> Self {
        Self {
            grid,
            fit,
            bounds,
            occupied,
            field_bytes,
            field_chunks: 0,
            first_chunk: 0,
        }
    }

    /// Everything about the level itself, for storing in a file.
    pub(crate) fn to_words(self) -> [u32; ENTRY_WORDS] {
        let [x, y, z] = self.grid.lower.to_array().map(f32::to_bits);
        let [across, up, deep] = self.grid.dims.to_array();
        let fit = match self.fit {
            Fit::Scalar => 0,
            Fit::Directional => 1,
        };
        let (low, high) = self.bounds.unwrap_or_default();
        let [a, b, c] = low.to_array().map(f32::to_bits);
        let [d, e, f] = high.to_array().map(f32::to_bits);
        let edge = self.grid.edge.to_bits();
        let (occupied, bytes) = (self.occupied, self.field_bytes);
        [
            x, y, z, edge, across, up, deep, fit, a, b, c, d, e, f, occupied, bytes,
        ]
    }

    /// Reads the result of [`Self::to_words`]. Returns an error if it makes no sense.
    pub(crate) fn from_words(w: &[u32; ENTRY_WORDS]) -> Result<Self> {
        let vec = |i: usize| Vec3::from_array([w[i], w[i + 1], w[i + 2]].map(f32::from_bits));
        let grid = Grid {
            lower: vec(0),
            edge: f32::from_bits(w[3]),
            dims: UVec3::new(w[4], w[5], w[6]),
        };
        grid.validate()?;
        let fit = match w[7] {
            0 => Fit::Scalar,
            1 => Fit::Directional,
            _ => return Err(Error::Invalid("unknown fit")),
        };
        let (lo, hi, occupied) = (vec(8), vec(11), w[14]);
        if occupied > grid.cells()
            || (occupied == 0 && (lo != Vec3::ZERO || hi != Vec3::ZERO))
            || (occupied != 0
                && !(grid.lower.cmple(lo).all()
                    && lo.cmple(hi).all()
                    && hi.cmple(grid.upper()).all()))
        {
            return Err(Error::Invalid("occupied bounds"));
        }
        let bounds = (occupied != 0).then_some((lo, hi));
        Ok(Self::new((grid, fit), bounds, occupied, w[15]))
    }

    /// The largest size a field can have with this grid and number of occupied cells.
    pub(crate) fn most_bytes(&self) -> u64 {
        4 * (4 + self.blocks() as u64 * 3 + u64::from(self.occupied) * 6)
    }

    fn blocks(&self) -> usize {
        self.grid.cells() as usize / 64
    }

    /// Bytes needed for this level in a `.voxlets` file, excluding headers and error data.
    pub fn original_bytes(&self) -> usize {
        4 * (self.blocks() * 3 + self.occupied as usize * self.fit.stride())
    }

    /// Validate a complete decoded field. Returns an error if its structure, size or
    /// occupancy disagrees with the expected layout and level. See [`FieldCheck`] for
    /// incremental validation.
    pub fn check_field(&self, layout: Layout, bytes: &[u8]) -> Result<()> {
        let mut check = FieldCheck::new(*self, layout);
        check.feed(bytes)?;
        check.finish()
    }

    /// Validate the field with [`Self::check_field`], then return occupied cell
    /// coordinates in ascending [`Grid::index`] order. Invalid fields return the same
    /// error as the check.
    pub fn occupied_cells(&self, layout: Layout, field: &[u8]) -> Result<Vec<UVec3>> {
        self.check_field(layout, field)?;
        let word = |i: usize| u32::from_le_bytes(field.as_chunks::<4>().0[i]);
        let row = |at: usize| [word(at), word(at + 1), word(at + 2)];
        let start = if layout.verbatim() { 0 } else { 4 };
        let dims = self.grid.dims / 4;

        // In a flat directory the block index selects its row directly.
        if start == 0 || word(0) & GROUPS == 0 {
            let blocks = (0..self.blocks()).map(|i| {
                let [lo, hi, _] = row(start + 3 * i);
                (i as u32, [lo, hi])
            });
            return Ok(cells_in(self.grid, blocks));
        }

        // Each sparse group covers up to 4 × 4 × 4 blocks. The first two words mark
        // blocks with rows. The third points to the first such row.
        let groups = (dims + 3) / 4;
        let mut blocks = vec![];
        for group in 0..groups.element_product() {
            let [lo, hi, first] = row(start + 3 * group as usize);
            let base = 4 * UVec3::new(
                group % groups.x,
                group / groups.x % groups.y,
                group / groups.x / groups.y,
            );
            let mask = u64::from(lo) | u64::from(hi) << 32;
            let bits = (0..64).filter(|bit| mask >> bit & 1 != 0);
            for (n, bit) in bits.enumerate() {
                let b = base + UVec3::new(bit % 4, bit / 4 % 4, bit / 16);
                let [lo, hi, _] = row(first as usize + 3 * n);
                blocks.push((b.x + dims.x * (b.y + dims.y * b.z), [lo, hi]));
            }
        }
        blocks.sort_unstable();
        Ok(cells_in(self.grid, blocks.into_iter()))
    }
}

/// Validate a decoded field in pieces before drawing it. Feed the pieces in order and
/// call [`Self::finish`] after the last one. The check covers the header, directory
/// offsets and occupancy, and the occupied bounds unless empty blocks are left out.
/// It does not inspect material values.
#[derive(Clone, Copy, Debug)]
pub struct FieldCheck {
    entry: LevelEntry,
    layout: Layout,
    // Measure positions in 32-bit words from the field's start.
    at: usize,
    header: [u32; 4],
    prefix: usize,
    end: usize,
    row: [u32; 3],
    // Group counts along each axis. A flat directory has no groups.
    groups: UVec3,
    // Word offset where the next group's block rows must begin.
    cursor: usize,
    total: u32,
    // First and last occupied cells along each axis, for flat directories only.
    low: UVec3,
    high: UVec3,
    // Header words to compare across levels of the same asset.
    sibling: Option<[u32; 2]>,
}

/// The first and last columns, rows and layers with occupied cells in a block of 4 × 4 × 4.
/// Pass a mask that isn't zero.
fn extent(mask: u64) -> [UVec3; 2] {
    const X: u64 = 0x1111_1111_1111_1111;
    const Y: u64 = 0x000f_000f_000f_000f;
    const Z: u64 = 0xffff;
    let used = |axis: u64, step: u32| (0..4).filter(move |i| mask & (axis << (step * i)) != 0);
    let axes = [(X, 1), (Y, 4), (Z, 16)];
    let first = axes.map(|(axis, step)| used(axis, step).next().unwrap_or(0));
    let last = axes.map(|(axis, step)| used(axis, step).next_back().unwrap_or(0));
    [first, last].map(UVec3::from_array)
}

impl FieldCheck {
    /// Start checking a single field against its directory entry and file layout.
    pub fn new(entry: LevelEntry, layout: Layout) -> Self {
        let prefix = if layout.verbatim() { 0 } else { 4 };
        Self {
            entry,
            layout,
            at: 0,
            header: [0; 4],
            prefix,
            end: prefix + entry.blocks() * 3,
            row: [0; 3],
            groups: UVec3::ZERO,
            cursor: 0,
            total: 0,
            low: UVec3::MAX,
            high: UVec3::ZERO,
            sibling: None,
        }
    }

    /// Compare the constant colour and normal format with a previously checked level
    /// from the same file. This check applies to fields with headers. When two levels
    /// appear together they share these settings.
    pub fn matching(self, field: &[u8]) -> Self {
        let words = field.as_chunks::<4>().0;
        let sibling = match words {
            [code, color, ..] if self.prefix > 0 => Some([*code, *color].map(u32::from_le_bytes)),
            _ => None,
        };
        Self { sibling, ..self }
    }

    /// Supply the next piece in field order. Each piece must contain whole four-byte
    /// words. Misaligned input, excess bytes and invalid headers or directory entries
    /// return errors.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<()> {
        let (words, tail) = bytes.as_chunks::<4>();
        if !tail.is_empty() || self.at + words.len() > self.entry.field_bytes as usize / 4 {
            return Err(Error::Invalid("field length"));
        }
        let last = self.at + words.len();
        for word in words {
            if self.at >= self.prefix && self.at >= self.end {
                break;
            }
            let word = u32::from_le_bytes(*word);
            if self.at < self.prefix {
                self.header[self.at] = word;
                if self.at + 1 == self.prefix {
                    self.start()?;
                }
            } else {
                let i = self.at - self.prefix;
                self.row[i % 3] = word;
                if i % 3 == 2 {
                    self.block(i / 3)?;
                }
            }
            self.at += 1;
        }
        self.at = last;
        Ok(())
    }

    /// Complete validation after the last piece. A missing byte, incorrect size or
    /// wrong occupied cell count makes the field unsafe to draw and returns an error.
    pub fn finish(self) -> Result<()> {
        let words = self.entry.field_bytes as usize / 4;
        if self.at != words || words < self.end {
            return Err(Error::Invalid("field length"));
        }
        if self.total != self.entry.occupied {
            return Err(Error::Invalid("field occupancy"));
        }
        if self.prefix == 0 && words != self.end + self.records() * self.entry.fit.stride() {
            return Err(Error::Invalid("field size"));
        }
        if self.groups == UVec3::ZERO {
            let grid = self.entry.grid;
            let place = |cell: UVec3| grid.lower + cell.as_vec3() * grid.edge;
            let found = (self.total != 0).then(|| (place(self.low), place(self.high + 1)));
            if found != self.entry.bounds {
                return Err(Error::Invalid("field bounds"));
            }
        }
        Ok(())
    }

    fn records(&self) -> usize {
        self.entry.occupied as usize
    }

    fn start(&mut self) -> Result<()> {
        use Encoding::*;
        let Layout { encoding, sparse } = self.layout;
        let [code, color, payload, end] = self.header;
        let has = |bit: u32| code & bit != 0;
        if self.sibling.is_some_and(|[other, constant]| {
            (code ^ other) & (CONSTANT | NORMALS) != 0 || (has(CONSTANT) && color != constant)
        }) {
            return Err(Error::Invalid("mips use different material formats"));
        }
        if code & 255 & !(CONSTANT | NORMALS | HALF | GROUPS) != 0
            || (has(CONSTANT) && encoding == Original)
            || (has(NORMALS) && !matches!(encoding, Normals8 | Compact))
            || (has(HALF)
                && (!matches!(encoding, HalfRate | Compact) || self.entry.fit != Fit::Scalar))
            || (has(GROUPS) && !sparse)
        {
            return Err(Error::Invalid("field flags"));
        }
        let stride = usize::from(!has(CONSTANT))
            + match (has(NORMALS), has(HALF)) {
                (true, true) => 2,
                (true, false) | (false, true) => 3,
                (false, false) => self.entry.fit.stride() - 1,
            };
        let rates = if has(HALF) && !has(NORMALS) {
            self.records().div_ceil(2)
        } else {
            0
        };
        let (payload, end) = (payload as usize, end as usize);
        if code >> 8 != stride as u32
            || payload != end + rates
            || self.entry.field_bytes as usize / 4 != payload + stride * self.records()
        {
            return Err(Error::Invalid("field header"));
        }
        if has(GROUPS) {
            self.groups = (self.entry.grid.dims / 4 + 3) / 4;
            self.cursor = 4 + self.groups.element_product() as usize * 3;
            if end < self.cursor || !(end - self.cursor).is_multiple_of(3) {
                return Err(Error::Invalid("field directory"));
            }
            self.end = end;
        } else if end != self.end {
            return Err(Error::Invalid("field directory"));
        }
        Ok(())
    }

    fn block(&mut self, index: usize) -> Result<()> {
        let [lo, hi, value] = self.row;
        let n = lo.count_ones() + hi.count_ones();
        let count = self.groups.element_product();
        if count == 0 {
            // Rows with voxels record how many come before them. Empty ones say how far rays
            // can jump in each of eight directions, which is at least one block.
            let jumps = || (0..8).all(|direction| value >> (4 * direction) & 15 != 0);
            let valid = if n > 0 { value == self.total } else { jumps() };
            if !valid {
                return Err(Error::Invalid("field block offset"));
            }
            if n > 0 {
                let base = self.entry.grid.coords(64 * index as u32);
                let [first, last] = extent(u64::from(lo) | u64::from(hi) << 32);
                self.low = self.low.min(base + first);
                self.high = self.high.max(base + last);
            }
        } else if index < count as usize {
            if value as usize != self.cursor {
                return Err(Error::Invalid("field group offset"));
            }
            let group = index as u32;
            let g = self.groups;
            let base = 4 * UVec3::new(group % g.x, group / g.x % g.y, group / g.x / g.y);
            let mut mask = u64::from(lo) | (u64::from(hi) << 32);
            while mask != 0 {
                let bit = mask.trailing_zeros();
                mask &= mask - 1;
                let block = base + UVec3::new(bit % 4, bit / 4 % 4, bit / 16);
                if block.cmpge(self.entry.grid.dims / 4).any() {
                    return Err(Error::Invalid("field group"));
                }
            }
            self.cursor += 3 * n as usize;
            if index + 1 == count as usize && self.cursor != self.end {
                return Err(Error::Invalid("field groups"));
            }
            return Ok(());
        } else if n == 0
            || value
                .checked_add(n)
                .is_none_or(|last| last > self.entry.occupied)
        {
            // Sparse rows arrive in group order, so check each range against the
            // total cell count.
            return Err(Error::Invalid("field block"));
        }
        // Each grid block contributes at most 64 occupied cells.
        self.total += n;
        Ok(())
    }
}

/// Describe where the next coarser level (the parent) can replace this level. The
/// error and occupancy of each region let you choose a level for it without loading
/// either field.
#[derive(Clone, Debug, PartialEq)]
pub struct Cuts {
    pub errors: Vec<f32>,
    occupied: Vec<u32>,
}

impl Cuts {
    fn byte_len(regions: usize) -> usize {
        4 * (regions + regions.div_ceil(16))
    }
    fn new(data: &Voxels, level: usize) -> Option<Self> {
        let (parent, errors) = data.cluster(level)?;
        let mut occupied = vec![0u32; errors.len().div_ceil(16)];
        let fine = &data.levels()[level];
        let dims = fine.grid().dims / 4;
        let regions = parent.grid().dims / 4;
        for (block, h) in fine.words()[..fine.header()]
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            if h[0] | h[1] != 0 {
                let i = block as u32;
                let p = UVec3::new(i % dims.x, i / dims.x % dims.y, i / dims.x / dims.y) / 2;
                let region = (p.x + regions.x * (p.y + regions.y * p.z)) as usize;
                occupied[region / 16] |= 1 << (region % 16 * 2);
            }
        }
        for (region, h) in parent.words()[..parent.header()]
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            if h[0] | h[1] != 0 {
                occupied[region / 16] |= 2 << (region % 16 * 2);
            }
        }
        Some(Self {
            errors: errors.to_vec(),
            occupied,
        })
    }
    pub fn heap_bytes(&self) -> usize {
        4 * (self.errors.capacity() + self.occupied.capacity())
    }
    /// Return two flags indicating whether the region contains occupied cells in the
    /// fine level and in its parent, respectively. Use a region index below
    /// `errors.len()`. An index beyond the occupancy storage panics.
    pub fn occupied(&self, region: usize) -> (bool, bool) {
        let bits = self.occupied[region / 16] >> (region % 16 * 2);
        (bits & 1 != 0, bits & 2 != 0)
    }
    fn encode(&self) -> Vec<u8> {
        self.errors
            .iter()
            .map(|e| e.to_bits())
            .chain(self.occupied.iter().copied())
            .flat_map(u32::to_le_bytes)
            .collect()
    }
    fn decode(regions: usize, bytes: &[u8]) -> Result<Self> {
        if bytes.len() != Self::byte_len(regions) {
            return Err(Error::Invalid("cut data length"));
        }
        let mut words = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b));
        let errors: Vec<_> = words.by_ref().take(regions).map(f32::from_bits).collect();
        if errors.iter().any(|e| !e.is_finite() || *e < 0.) {
            return Err(Error::Invalid("cut error"));
        }
        Ok(Self {
            errors,
            occupied: words.collect(),
        })
    }
}

/// The checked list of levels and chunk locations in one file. Individual chunks
/// still need verification when read.
#[derive(Clone, Debug, PartialEq)]
pub struct Directory {
    source: [u8; 16],
    layout: Layout,
    levels: Vec<LevelEntry>,
    // Chunks start with the fallback. Each finer field precedes its cut data.
    chunks: Vec<Chunk>,
}

fn directory_len(levels: usize, chunks: usize) -> usize {
    HEADER_BYTES + levels * LEVEL_BYTES + chunks * CHUNK_BYTES
}

fn header_word(header: &[u8; HEADER_BYTES], i: usize) -> u32 {
    let at = 24 + i * 4;
    u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]])
}

fn counts(header: &[u8; HEADER_BYTES]) -> Result<(usize, usize)> {
    if &header[..8] != MAGIC {
        return Err(Error::Invalid("stream magic or version"));
    }
    let levels = header_word(header, 0) as usize;
    let chunks = header_word(header, 1) as usize;
    if !(1..=MAX_LEVELS).contains(&levels) || !(levels..=MAX_CHUNKS).contains(&chunks) {
        return Err(Error::Invalid("stream directory size"));
    }
    Ok((levels, chunks))
}

/// Return the length of the file prefix containing the directory and fallback.
/// Invalid format identifiers or counts return an error. The header checksum has yet
/// to be verified, so check the length against your budget before allocating.
pub fn head_len(header: &[u8; HEADER_BYTES]) -> Result<u64> {
    let (levels, chunks) = counts(header)?;
    Ok(directory_len(levels, chunks) as u64 + u64::from(header_word(header, 3)))
}

impl Directory {
    pub fn source_hash(&self) -> [u8; 16] {
        self.source
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    /// Levels in the same order as [`Voxels::levels`], starting with the finest.
    pub fn levels(&self) -> &[LevelEntry] {
        &self.levels
    }
    /// Decode these chunks in order to reconstruct the level's GPU field. Panics if
    /// `level` is out of range.
    pub fn field_chunks(&self, level: usize) -> &[Chunk] {
        let l = &self.levels[level];
        &self.chunks[l.first_chunk..l.first_chunk + l.field_chunks as usize]
    }
    /// Find the chunk describing where the parent can replace this level. Returns
    /// `None` for the coarsest level. Panics if `level` is out of range.
    pub fn cut_chunk(&self, level: usize) -> Option<&Chunk> {
        let l = &self.levels[level];
        (level + 1 < self.levels.len())
            .then(|| &self.chunks[l.first_chunk + l.field_chunks as usize])
    }
    /// File byte range for the entire stored field, excluding cut data. Panics if
    /// `level` is out of range.
    pub fn field_range(&self, level: usize) -> Range<u64> {
        let chunks = self.field_chunks(level);
        let last = chunks[chunks.len() - 1];
        chunks[0].offset..last.offset + u64::from(last.stored)
    }
    /// Parse the decoded bytes of [`Self::cut_chunk`]. Returns an error for a
    /// level without a parent, a wrong byte count or a negative or nonfinite
    /// error score.
    pub fn decode_cuts(&self, level: usize, bytes: &[u8]) -> Result<Cuts> {
        let parent = level
            .checked_add(1)
            .and_then(|parent| self.levels.get(parent))
            .ok_or(Error::Invalid("mip has no parent"))?;
        Cuts::decode(parent.blocks(), bytes)
    }
    /// Bytes reserved for level and chunk metadata, excluding allocator overhead.
    pub fn heap_bytes(&self) -> usize {
        self.levels.capacity() * size_of::<LevelEntry>()
            + self.chunks.capacity() * size_of::<Chunk>()
    }
    pub fn directory_len(&self) -> usize {
        directory_len(self.levels.len(), self.chunks.len())
    }
    /// Length in bytes of the file prefix containing the directory and the entire
    /// fallback field.
    pub fn head_len(&self) -> u64 {
        self.field_range(self.levels.len() - 1).end
    }
    pub fn file_len(&self) -> u64 {
        self.chunks
            .last()
            .map_or(0, |c| c.offset + u64::from(c.stored))
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.directory_len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.source);
        let fallback = self
            .field_chunks(self.levels.len() - 1)
            .iter()
            .map(|c| c.stored)
            .fold(0u32, u32::wrapping_add);
        let mut put = |words: &[u32]| {
            out.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        };
        put(&[
            self.levels.len() as u32,
            self.chunks.len() as u32,
            self.layout.tag(),
            fallback,
            0, // Reserve this word for the directory checksum.
            0,
        ]);
        for l in &self.levels {
            put(&l.to_words());
            put(&[l.field_chunks]);
        }
        for c in &self.chunks {
            put(&[
                c.offset as u32,
                (c.offset >> 32) as u32,
                c.stored,
                c.decoded,
                c.crc,
                c.codec as u32,
            ]);
        }
        let crc = crc32(&out);
        out[CRC_AT..CRC_AT + 4].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Parse and check the directory at the start of `bytes`. The entire directory
    /// must be present. Truncated or inconsistent metadata and checksum mismatches
    /// return an error. Field data may follow.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let header = bytes
            .first_chunk::<HEADER_BYTES>()
            .ok_or(Error::Invalid("short stream header"))?;
        let (level_count, chunk_count) = counts(header)?;
        let mut head = bytes
            .get(..directory_len(level_count, chunk_count))
            .ok_or(Error::Invalid("short stream directory"))?
            .to_vec();
        head[CRC_AT..CRC_AT + 4].fill(0);
        if crc32(&head) != header_word(header, 4) {
            return Err(Error::Invalid("stream directory checksum"));
        }
        if header_word(header, 5) != 0 {
            return Err(Error::Invalid("reserved stream field"));
        }
        let mut source = [0; 16];
        source.copy_from_slice(&header[8..24]);
        let layout = Layout::from_tag(header_word(header, 2))?;

        // The length check covers every fixed-size entry below.
        let words: Vec<u32> = head[HEADER_BYTES..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let (level_words, chunk_words) = words.split_at(level_count * LEVEL_BYTES / 4);
        let mut levels = Vec::with_capacity(level_count);
        for w in level_words.as_chunks::<{ LEVEL_BYTES / 4 }>().0 {
            let [own @ .., field_chunks] = w;
            levels.push(LevelEntry {
                field_chunks: *field_chunks,
                ..LevelEntry::from_words(own)?
            });
        }
        check_chain(&levels)?;
        let mut chunks = Vec::with_capacity(chunk_count);
        for w in chunk_words.as_chunks::<{ CHUNK_BYTES / 4 }>().0 {
            chunks.push(Chunk {
                offset: u64::from(w[0]) | (u64::from(w[1]) << 32),
                stored: w[2],
                decoded: w[3],
                crc: w[4],
                codec: match w[5] {
                    0 => Codec::Raw,
                    1 => Codec::Zstd,
                    _ => return Err(Error::Invalid("chunk codec")),
                },
            });
        }

        // Each chunk must begin exactly where the directory or previous chunk ends.
        let mut end = directory_len(level_count, chunk_count) as u64;
        for c in &chunks {
            if c.offset != end
                || c.stored == 0
                || c.stored > c.decoded
                || !c.decoded.is_multiple_of(4)
                || (c.codec == Codec::Raw && c.stored != c.decoded)
            {
                return Err(Error::Invalid("chunk range"));
            }
            end += u64::from(c.stored);
        }
        let mut next = 0usize;
        for k in (0..level_count).rev() {
            let regions = levels.get(k + 1).map(LevelEntry::blocks);
            let l = &mut levels[k];
            // Bound the decoded allocation independently of the checksum.
            let most = l.most_bytes();
            let fields = next
                .checked_add(l.field_chunks as usize)
                .and_then(|last| chunks.get(next..last))
                .filter(|c| !c.is_empty())
                .ok_or(Error::Invalid("field chunks"))?;
            let total: u64 = fields.iter().map(|c| u64::from(c.decoded)).sum();
            if total != u64::from(l.field_bytes) || total > most {
                return Err(Error::Invalid("field size"));
            }
            l.first_chunk = next;
            next += fields.len();
            if let Some(regions) = regions {
                if chunks
                    .get(next)
                    .is_none_or(|c| c.decoded as usize != Cuts::byte_len(regions))
                {
                    return Err(Error::Invalid("cut data size"));
                }
                next += 1;
            }
        }
        if next != chunks.len() {
            return Err(Error::Invalid("unreferenced chunks"));
        }
        let out = Self {
            source,
            layout,
            levels,
            chunks,
        };
        if head_len(header)? != out.head_len() {
            return Err(Error::Invalid("fallback size"));
        }
        Ok(out)
    }
}

/// Experimental settings for the layout, chunk size and fallback compression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub layout: Layout,
    /// Maximum decoded bytes per field chunk. Use a positive multiple of four or
    /// `None` for one chunk per field.
    pub chunk_bytes: Option<u32>,
    /// Skip compression for the coarsest level so it can be copied directly.
    pub raw_fallback: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            layout: Layout {
                encoding: Encoding::Compact,
                sparse: false,
            },
            chunk_bytes: None,
            raw_fallback: true,
        }
    }
}

/// Write the asset and return its directory. Have `compress` return one Zstandard
/// frame or `None` to store the original bytes. A frame is kept only if it saves
/// space.
///
/// For streaming, frames must declare their decoded size and use at most 4 MiB of
/// history. The writer does not verify these requirements. The built-in
/// `frames::Encoder` meets both with the `zstd` feature enabled.
///
/// Invalid chunk sizes, too many chunks, unrepresentable sizes and directory
/// validation failures return errors. Compression and I/O errors propagate to the
/// caller.
pub fn write(
    data: &Voxels,
    options: Options,
    mut compress: impl FnMut(&[u8]) -> Result<Option<Vec<u8>>>,
    mut out: impl Write,
) -> Result<Directory> {
    if options
        .chunk_bytes
        .is_some_and(|n| n == 0 || !n.is_multiple_of(4))
    {
        return Err(Error::Invalid("chunk size"));
    }
    let size = |n: usize| u32::try_from(n).map_err(|_| Error::Invalid("stream size"));
    let Layout { encoding, sparse } = options.layout;
    let profile = Profile::new(data);
    let last = data.levels().len() - 1;
    // Count one cut chunk per finer level plus all field chunks before compressing.
    let mut count = last;
    for (k, l) in data.levels().iter().enumerate() {
        let bytes = profile.plan(l, k, encoding, sparse).byte_len();
        count += options
            .chunk_bytes
            .map_or(1, |n| bytes.div_ceil(n as usize));
        if count > MAX_CHUNKS {
            return Err(Error::Invalid("chunk size makes too many chunks"));
        }
    }
    let mut levels = Vec::with_capacity(last + 1);
    let mut chunks: Vec<Chunk> = Vec::new();
    let mut payload: Vec<u8> = Vec::new();
    for (k, l) in data.levels().iter().enumerate().rev() {
        let mut push = |raw: &[u8], keep: bool| -> Result<()> {
            let frame = if keep { None } else { compress(raw)? };
            let (codec, stored) = match &frame {
                Some(f) if f.len() < raw.len() => (Codec::Zstd, f.as_slice()),
                _ => (Codec::Raw, raw),
            };
            chunks.push(Chunk {
                offset: payload.len() as u64,
                stored: size(stored.len())?,
                decoded: size(raw.len())?,
                crc: crc32(stored),
                codec,
            });
            payload.extend_from_slice(stored);
            Ok(())
        };
        let words = profile.plan(l, k, encoding, sparse).encode(l);
        let field: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let part = options.chunk_bytes.map_or(field.len(), |n| n as usize);
        for raw in field.chunks(part) {
            push(raw, k == last && options.raw_fallback)?;
        }
        if let Some(cuts) = Cuts::new(data, k) {
            push(&cuts.encode(), false)?;
        }
        levels.push(LevelEntry {
            grid: l.grid(),
            fit: l.fit(),
            bounds: profile.occupied_bounds(k),
            occupied: size(l.occupied())?,
            field_bytes: size(field.len())?,
            field_chunks: size(field.len().div_ceil(part))?,
            first_chunk: 0,
        });
    }
    levels.reverse();
    let start = directory_len(levels.len(), chunks.len()) as u64;
    for c in &mut chunks {
        c.offset += start;
    }
    let mut first = 0;
    for (k, l) in levels.iter_mut().enumerate().rev() {
        l.first_chunk = first;
        first += l.field_chunks as usize + usize::from(k < last);
    }
    let bytes = Directory {
        source: data.source_hash(),
        layout: options.layout,
        levels,
        chunks,
    }
    .encode();
    // Validate the directory before writing any bytes.
    let directory = Directory::decode(&bytes)?;
    out.write_all(&bytes)?;
    out.write_all(&payload)?;
    Ok(directory)
}

/// A blocking reader that caches the directory and stored fallback. It reads finer
/// levels on demand from a seekable source.
pub struct Archive<R> {
    reader: R,
    directory: Directory,
    head: Vec<u8>,
    limit: usize,
    bytes_read: u64,
}

impl<R: Read + Seek> Archive<R> {
    /// Read and check the directory and cache the coarsest level. Opening fails on
    /// I/O errors, invalid metadata or a prefix larger than `limit` bytes. The same
    /// limit applies separately to each stored chunk and each decoded cut table on
    /// later reads. You supply the decoded field buffer.
    pub fn open(mut reader: R, limit: usize) -> Result<Self> {
        let mut header = [0; HEADER_BYTES];
        reader.seek(SeekFrom::Start(0))?;
        reader.read_exact(&mut header)?;
        let len = head_len(&header)?;
        if len > limit as u64 {
            return Err(Error::Invalid("fallback exceeds the read budget"));
        }
        let mut head = vec![0; len as usize];
        head[..HEADER_BYTES].copy_from_slice(&header);
        reader.read_exact(&mut head[HEADER_BYTES..])?;
        Ok(Self {
            reader,
            directory: Directory::decode(&head)?,
            head,
            limit,
            bytes_read: len,
        })
    }
    pub fn directory(&self) -> &Directory {
        &self.directory
    }
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Fill `out` with a validated GPU field. Its length must equal
    /// [`LevelEntry::field_bytes`]. The fallback needs no further reads.
    /// Invalid levels, size mismatches and budget overruns return errors, as do
    /// failed reads, decoding or validation. Discard `out` on error. See
    /// [`Chunk::decode_into`] for the decoder contract.
    pub fn read_field(
        &mut self,
        level: usize,
        out: &mut [u8],
        mut decompress: impl FnMut(&[u8], &mut [u8]) -> Result<usize>,
    ) -> Result<()> {
        let entry = *self
            .directory
            .levels
            .get(level)
            .ok_or(Error::Invalid("mip"))?;
        if out.len() != entry.field_bytes as usize {
            return Err(Error::Invalid("field length"));
        }
        let mut at = 0;
        for i in 0..entry.field_chunks as usize {
            let c = self.directory.chunks[entry.first_chunk + i];
            let end = at + c.decoded as usize;
            self.read_chunk(c, &mut out[at..end], &mut decompress)?;
            at = end;
        }
        entry.check_field(self.directory.layout, out)
    }

    /// Read the level's regional substitution data. The coarsest level has no parent
    /// and returns `None`. Invalid levels, budget overruns, read errors and invalid
    /// data return errors. Use the decoder contract in [`Chunk::decode_into`].
    pub fn read_cuts(
        &mut self,
        level: usize,
        decompress: impl FnMut(&[u8], &mut [u8]) -> Result<usize>,
    ) -> Result<Option<Cuts>> {
        if level >= self.directory.levels.len() {
            return Err(Error::Invalid("mip"));
        }
        let Some(&c) = self.directory.cut_chunk(level) else {
            return Ok(None);
        };
        self.admit(c.decoded)?;
        let mut out = vec![0; c.decoded as usize];
        self.read_chunk(c, &mut out, decompress)?;
        self.directory.decode_cuts(level, &out).map(Some)
    }

    fn admit(&self, bytes: u32) -> Result<()> {
        if bytes as usize > self.limit {
            return Err(Error::Invalid("chunk exceeds the read budget"));
        }
        Ok(())
    }

    fn read_chunk(
        &mut self,
        c: Chunk,
        out: &mut [u8],
        decompress: impl FnMut(&[u8], &mut [u8]) -> Result<usize>,
    ) -> Result<()> {
        if c.offset + u64::from(c.stored) <= self.head.len() as u64 {
            let start = c.offset as usize;
            let stored = &self.head[start..start + c.stored as usize];
            return c.decode_into(stored, out, decompress);
        }
        self.admit(c.stored)?;
        let mut stored = vec![0; c.stored as usize];
        self.reader.seek(SeekFrom::Start(c.offset))?;
        self.reader.read_exact(&mut stored)?;
        self.bytes_read += u64::from(c.stored);
        c.decode_into(&stored, out, decompress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Level;
    use std::io::{self, Cursor};

    const ENCODINGS: [Encoding; 5] = [
        Encoding::Original,
        Encoding::Lossless,
        Encoding::HalfRate,
        Encoding::Normals8,
        Encoding::Compact,
    ];

    fn data(fit: Fit) -> Voxels {
        let fine = Grid {
            dims: UVec3::new(36, 20, 28),
            lower: Vec3::splat(-1.),
            edge: 0.125,
        };
        let mut r = [
            0x123456,
            0xb0003c00,
            0x38003000,
            0x3400b100,
            1.25f32.to_bits(),
            0,
        ];
        if fit == Fit::Directional {
            r[4] = 0x40004000;
            r[5] = 0x3c00;
        }
        let mid = cluster_grid(fine);
        let coarse = cluster_grid(mid);
        let level =
            |g: Grid, ids: &[u32]| Level::pack(g, fit, ids.iter().map(|&i| (i, r))).unwrap();
        let n = fine.cells();
        Voxels::exact(
            [7; 16],
            vec![
                level(fine, &[0, 31, 32, 63, 65, n - 17, n - 1]),
                level(mid, &[0, 9, mid.cells() - 1]),
                level(coarse, &[0, 1]),
            ],
        )
        .unwrap()
    }

    // Repeated words give predictable compressed sizes without requiring Zstandard.
    fn squeeze(raw: &[u8]) -> Result<Option<Vec<u8>>> {
        let mut out = Vec::new();
        for run in raw.as_chunks::<4>().0.chunk_by(|a, b| a == b) {
            out.extend((run.len() as u32).to_le_bytes());
            out.extend(run[0]);
        }
        Ok(Some(out))
    }
    fn expand(src: &[u8], out: &mut [u8]) -> Result<usize> {
        let mut at = 0;
        for run in src.chunks(8) {
            let Some((n, word)) = run.split_first_chunk::<4>() else {
                return Err(Error::Invalid("run"));
            };
            for _ in 0..u32::from_le_bytes(*n) {
                out.get_mut(at..at + 4)
                    .ok_or(Error::Invalid("oversized run"))?
                    .copy_from_slice(word);
                at += 4;
            }
        }
        Ok(at)
    }
    fn raw(_: &[u8]) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    fn never(_: &[u8], _: &mut [u8]) -> Result<usize> {
        panic!("raw data must not reach the decompressor")
    }
    fn field(archive: &mut Archive<impl Read + Seek>, k: usize) -> Result<Vec<u8>> {
        let mut out = vec![0; archive.directory().levels()[k].field_bytes as usize];
        archive.read_field(k, &mut out, expand)?;
        Ok(out)
    }

    #[test]
    fn checksum_matches_the_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
        // Cover each possible tail length after the eight-byte checksum loop.
        let bytes: Vec<u8> = (0..67u32).map(|i| (i * 37 + 11) as u8).collect();
        for n in 0..bytes.len() {
            let simple = !bytes[..n].iter().fold(!0u32, |c, &b| {
                CRC_TABLES[0][((c ^ u32::from(b)) & 255) as usize] ^ (c >> 8)
            });
            assert_eq!(crc32(&bytes[..n]), simple);
        }
    }

    #[test]
    fn incremental_check_agrees_at_every_split() {
        for fit in [Fit::Scalar, Fit::Directional] {
            let data = data(fit);
            for encoding in ENCODINGS {
                for sparse in [false, true] {
                    let options = Options {
                        layout: Layout { encoding, sparse },
                        ..Default::default()
                    };
                    let mut file = Vec::new();
                    let dir = write(&data, options, raw, &mut file).unwrap();
                    let mut a = Archive::open(Cursor::new(&file), 1 << 20).unwrap();
                    let bytes = field(&mut a, 1).unwrap();
                    let start = FieldCheck::new(dir.levels()[1], options.layout);
                    for cut in (0..=bytes.len()).step_by(4) {
                        let mut check = start;
                        check.feed(&bytes[..cut]).unwrap();
                        assert_eq!(check.finish().is_ok(), cut == bytes.len());
                        check.feed(&bytes[cut..]).unwrap();
                        check.finish().unwrap();
                        assert!(check.feed(&[0; 4]).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn empty_blocks_need_a_jump_in_every_direction() {
        let data = data(Fit::Scalar);
        let options = Options::default();
        let dir = write(&data, options, raw, &mut Vec::new()).unwrap();
        let level = &data.levels()[0];
        let headers = level.words()[..level.grid().cells() as usize / 64 * 3].as_chunks::<3>();
        let empty = headers.0.iter().position(|h| h[0] | h[1] == 0).unwrap();
        for direction in 0..8 {
            let mut words = level.words().to_vec();
            words[3 * empty + 2] &= !(15 << (4 * direction));
            let mut check = FieldCheck::new(dir.levels()[0], options.layout);
            assert!(check.feed(bytemuck::cast_slice(&words)).is_err());
        }
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn zstd_frames_are_exact_and_independent() {
        let data = data(Fit::Scalar);
        let mut encoder = frames::Encoder::new(3).unwrap();
        let mut decoder = frames::Decoder::new().unwrap();
        for chunk_bytes in [None, Some(1024)] {
            let options = Options {
                chunk_bytes,
                ..Default::default()
            };
            let mut plain = Vec::new();
            write(&data, options, raw, &mut plain).unwrap();
            let mut file = Vec::new();
            let dir = write(&data, options, |b| encoder.compress(b), &mut file).unwrap();
            assert!(dir.chunks.iter().any(|c| c.codec == Codec::Zstd));
            assert!(file.len() < plain.len());
            let mut packed = Archive::open(Cursor::new(&file), 1 << 20).unwrap();
            let mut loose = Archive::open(Cursor::new(&plain), 1 << 20).unwrap();
            for k in (0..3).rev() {
                let mut out = vec![0; dir.levels()[k].field_bytes as usize];
                packed
                    .read_field(k, &mut out, |s, d| decoder.decompress(s, d))
                    .unwrap();
                assert_eq!(out, field(&mut loose, k).unwrap());
            }
        }
        let source: Vec<u8> = (0..4096u32).map(|i| (i / 64) as u8).collect();
        let frame = encoder.compress(&source).unwrap().unwrap();
        let mut out = vec![0; source.len()];
        assert_eq!(decoder.decompress(&frame, &mut out).unwrap(), 4096);
        assert_eq!(out, source);
        // Reject incomplete, misreported and concatenated frames, including any
        // trailing bytes.
        assert!(decoder.decompress(&frame, &mut out[..4095]).is_err());
        assert!(decoder.decompress(&frame, &mut vec![0; 4097]).is_err());
        for n in 0..frame.len() {
            assert!(decoder.decompress(&frame[..n], &mut out).is_err());
        }
        assert!(
            decoder
                .decompress(&[&frame[..], &[0]].concat(), &mut out)
                .is_err()
        );
        assert!(
            decoder
                .decompress(&[&frame[..], &frame[..]].concat(), &mut vec![0; 8192])
                .is_err()
        );
        // Reuse the decoder immediately after a failed chunk.
        assert_eq!(decoder.decompress(&frame, &mut out).unwrap(), 4096);
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn zstd_streams_through_a_small_buffer_with_bounded_history() {
        let mut encoder = frames::Encoder::new(3).unwrap();
        let mut decoder = frames::Decoder::new().unwrap();
        let mut run = |frame: &[u8], len: usize, room: usize| -> Result<Vec<u8>> {
            let mut out = Vec::new();
            let mut most = 0;
            decoder.decompress_parts(frame, len, &mut vec![0; room], |part, heap| {
                assert!(part.len() == room || out.len() + part.len() == len);
                // Check workspace accounting on the first output callback.
                assert!(heap > 0 && (most == 0 || heap == most));
                most = heap;
                out.extend_from_slice(part);
                Ok(())
            })?;
            Ok(out)
        };
        let source: Vec<u8> = (0..4096u32).map(|i| (i * i / 64) as u8).collect();
        let frame = encoder.compress(&source).unwrap().unwrap();
        for room in [1, 7, 1024, 4095, 4096, 65536] {
            assert_eq!(run(&frame, 4096, room).unwrap(), source);
            assert!(run(&frame, 4095, room).is_err());
            assert!(run(&frame, 4097, room).is_err());
        }
        assert!(run(&frame, 4096, 0).is_err());
        for n in 0..frame.len() {
            assert!(run(&frame[..n], 4096, 1024).is_err());
        }
        assert!(run(&[&frame[..], &frame[..]].concat(), 8192, 1024).is_err());
        // A sink error must leave the decoder reusable.
        let mut stopped = frames::Decoder::new().unwrap();
        let stop = |_: &[u8], _| Err(Error::Invalid("stop"));
        assert!(
            stopped
                .decompress_parts(&frame, 4096, &mut [0; 64], stop)
                .is_err()
        );
        let mut again = vec![];
        let keep = |part: &[u8], _| {
            again.extend_from_slice(part);
            Ok(())
        };
        stopped
            .decompress_parts(&frame, 4096, &mut [0; 64], keep)
            .unwrap();
        assert_eq!(again, source);

        // Memory use should track the history window even for a much larger field.
        let large: Vec<u8> = (0..4u32 << 20)
            .flat_map(|i| (i.wrapping_mul(2654435761) >> 20).to_le_bytes())
            .collect();
        let frame = encoder.compress(&large).unwrap().unwrap();
        assert!(run(&frame, large.len(), 65536).unwrap() == large);
        assert!(decoder.heap_bytes() < 5 << 20);
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn every_level_stays_within_the_accepted_window() {
        // Use enough input to expose an uncapped history window.
        let source: Vec<u8> = (0..5u32 << 18)
            .flat_map(|i| (i >> 9).to_le_bytes())
            .collect();
        let mut decoder = frames::Decoder::new().unwrap();
        for level in [-5, 1, 3, 9, 16, 17, 19, 20, 22] {
            let mut encoder = frames::Encoder::new(level).unwrap();
            let frame = encoder.compress(&source).unwrap().unwrap();
            let mut at = 0;
            decoder
                .decompress_parts(&frame, source.len(), &mut vec![0; 65536], |part, heap| {
                    assert!(part == &source[at..at + part.len()] && heap < 5 << 20);
                    at += part.len();
                    Ok(())
                })
                .unwrap_or_else(|e| panic!("level {level}: {e}"));
            assert_eq!(at, source.len());
        }
    }

    #[test]
    fn layout_tags_are_fixed_file_values() {
        for (i, encoding) in ENCODINGS.into_iter().enumerate() {
            for sparse in [false, true] {
                let layout = Layout { encoding, sparse };
                assert_eq!(layout.tag(), i as u32 + 256 * u32::from(sparse));
                assert_eq!(Layout::from_tag(layout.tag()).unwrap(), layout);
            }
        }
        for tag in [5, 255, 512, 1 << 31, u32::MAX] {
            assert!(Layout::from_tag(tag).is_err());
        }
    }

    #[test]
    fn too_many_chunks_are_refused_before_compressing() {
        let grid = Grid {
            dims: UVec3::splat(64),
            lower: Vec3::ZERO,
            edge: 1.,
        };
        let cell = [0xff00, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0];
        let cells = (0..grid.cells() / 8).map(|i| (i * 8, cell));
        let data = Voxels::exact(
            [0; 16],
            vec![Level::pack(grid, Fit::Scalar, cells).unwrap()],
        )
        .unwrap();
        let options = Options {
            layout: Layout::default(),
            chunk_bytes: Some(4),
            raw_fallback: false,
        };
        let mut out = Vec::new();
        assert!(write(&data, options, |_| panic!("compressed"), &mut out).is_err());
        assert!(out.is_empty());
    }

    #[test]
    fn archive_allocations_respect_the_limit() {
        let mut file = Vec::new();
        let dir = write(&data(Fit::Scalar), Options::default(), raw, &mut file).unwrap();
        let most = |level| {
            let cut = dir.cut_chunk(level).unwrap().decoded;
            dir.field_chunks(level)[0].stored.max(cut) as usize
        };
        let limit = most(1).max(dir.head_len() as usize);
        assert!(most(0) > limit, "{limit}");
        let mut a = Archive::open(Cursor::new(&file), limit).unwrap();
        field(&mut a, 2).unwrap();
        field(&mut a, 1).unwrap();
        let before = a.bytes_read();
        assert!(field(&mut a, 0).is_err());
        assert_eq!(a.bytes_read(), before);
        let mut a = Archive::open(Cursor::new(&file), most(0)).unwrap();
        field(&mut a, 0).unwrap();
    }

    #[test]
    fn every_layout_and_chunk_policy_matches_the_encoder() {
        for fit in [Fit::Scalar, Fit::Directional] {
            let data = data(fit);
            let profile = Profile::new(&data);
            for encoding in ENCODINGS {
                for sparse in [false, true] {
                    for chunk_bytes in [None, Some(4), Some(64), Some(1 << 20)] {
                        for (compressed, raw_fallback) in
                            [(false, true), (true, true), (true, false)]
                        {
                            let options = Options {
                                layout: Layout { encoding, sparse },
                                chunk_bytes,
                                raw_fallback,
                            };
                            let mut file = Vec::new();
                            let codec = if compressed { squeeze } else { raw };
                            let dir = write(&data, options, codec, &mut file).unwrap();
                            assert_eq!(dir.file_len(), file.len() as u64);
                            assert_eq!(dir.source_hash(), data.source_hash());
                            let mut a = Archive::open(Cursor::new(&file), 1 << 20).unwrap();
                            assert_eq!(a.directory(), &dir);
                            for (k, l) in data.levels().iter().enumerate() {
                                let words = profile.plan(l, k, encoding, sparse).encode(l);
                                let want: Vec<_> =
                                    words.iter().flat_map(|w| w.to_le_bytes()).collect();
                                assert_eq!(field(&mut a, k).unwrap(), want);
                                let cells = dir.levels()[k].occupied_cells(options.layout, &want);
                                let occupied = (0..l.grid().cells())
                                    .map(|i| l.grid().coords(i))
                                    .filter(|&c| l.record(c).is_some());
                                assert_eq!(cells.unwrap(), occupied.collect::<Vec<_>>());
                                assert_eq!(dir.levels()[k].grid, l.grid());
                                assert_eq!(dir.levels()[k].bounds, profile.occupied_bounds(k));
                                let cuts = a.read_cuts(k, expand).unwrap();
                                assert_eq!(cuts, Cuts::new(&data, k));
                            }
                            for orphan in [2, 3, usize::MAX] {
                                assert!(dir.decode_cuts(orphan, &[]).is_err());
                            }
                            if raw_fallback {
                                assert!(dir.field_chunks(2).iter().all(|c| c.codec == Codec::Raw));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cut_occupancy_matches_both_fields() {
        let data = data(Fit::Scalar);
        for k in 0..2 {
            let cuts = Cuts::new(&data, k).unwrap();
            let (fine, parent) = (&data.levels()[k], &data.levels()[k + 1]);
            // One region covers four parent cells or eight fine cells on each axis.
            for region in 0..cuts.errors.len() {
                let base = parent.grid().coords(region as u32 * 64);
                let any = |l: &Level, base: UVec3, n: u32| {
                    (0..n * n * n).any(|i| {
                        l.record(base + UVec3::new(i % n, i / n % n, i / n / n))
                            .is_some()
                    })
                };
                assert_eq!(
                    cuts.occupied(region),
                    (any(fine, base * 2, 8), any(parent, base, 4))
                );
            }
        }
    }

    struct Stalled<'a> {
        inner: Cursor<&'a [u8]>,
        limit: u64,
    }
    impl Read for Stalled<'_> {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            if self.inner.position() + out.len() as u64 > self.limit {
                return Err(io::ErrorKind::WouldBlock.into());
            }
            self.inner.read(out)
        }
    }
    impl Seek for Stalled<'_> {
        fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
            self.inner.seek(to)
        }
    }

    #[test]
    fn fallback_is_usable_while_finer_reads_stall() {
        let mut file = Vec::new();
        let dir = write(&data(Fit::Scalar), Options::default(), squeeze, &mut file).unwrap();
        let limit = dir.head_len();
        assert!(limit < file.len() as u64);
        let reader = Stalled {
            inner: Cursor::new(&file[..]),
            limit,
        };
        let mut a = Archive::open(reader, 1 << 20).unwrap();
        let mut fallback = vec![0; dir.levels()[2].field_bytes as usize];
        a.read_field(2, &mut fallback, never).unwrap();
        assert_eq!(a.bytes_read(), limit);
        assert!(matches!(field(&mut a, 1), Err(Error::Io(_))));
        assert!(matches!(field(&mut a, 0), Err(Error::Io(_))));
        // Resume finer reads on the same archive once the source responds.
        a.reader.limit = u64::MAX;
        field(&mut a, 1).unwrap();
        field(&mut a, 0).unwrap();
    }

    #[test]
    fn rejects_truncation_and_corruption() {
        let mut file = Vec::new();
        let dir = write(&data(Fit::Scalar), Options::default(), squeeze, &mut file).unwrap();
        let load = |bytes: &[u8]| -> Result<()> {
            let mut a = Archive::open(Cursor::new(bytes), 1 << 20)?;
            for k in 0..3 {
                field(&mut a, k)?;
                a.read_cuts(k, expand)?;
            }
            Ok(())
        };
        load(&file).unwrap();
        for n in 0..file.len() {
            assert!(load(&file[..n]).is_err(), "accepted {n} bytes");
        }
        for i in 0..file.len() {
            let mut bad = file.clone();
            bad[i] ^= 0x10;
            assert!(load(&bad).is_err(), "accepted a change at byte {i}");
        }
        assert!(Archive::open(Cursor::new(&file), dir.head_len() as usize - 1).is_err());
    }

    #[test]
    fn rejects_bad_metadata_with_a_valid_checksum() {
        let mut file = Vec::new();
        let dir = write(&data(Fit::Scalar), Options::default(), squeeze, &mut file).unwrap();
        assert!(Directory::decode(&dir.encode()).is_ok());
        let edits: [fn(&mut Directory); 12] = [
            |d| d.chunks[1].offset += 4,
            |d| d.chunks[1].offset = 0,
            |d| d.chunks[0].offset = u64::MAX,
            |d| d.chunks[1].decoded = u32::MAX - 3,
            |d| d.chunks[1].stored = 0,
            |d| d.chunks[0].codec = Codec::Zstd,
            |d| d.levels[0].field_bytes += 4,
            |d| d.levels[0].field_chunks = 0,
            |d| d.levels[0].occupied = u32::MAX,
            |d| d.levels[0].grid.edge *= 0.5,
            |d| d.levels[1].fit = Fit::Directional,
            |d| d.levels[0].bounds = Some((Vec3::splat(-9.), Vec3::splat(9.))),
        ];
        for (i, edit) in edits.into_iter().enumerate() {
            let mut bad = dir.clone();
            edit(&mut bad);
            let decoded = Directory::decode(&bad.encode());
            if i == 5 {
                // The directory can describe a frame with no size savings. Its
                // decoded length must still match.
                let c = decoded.unwrap().chunks[0];
                let stored = &file[c.offset as usize..][..c.stored as usize];
                let mut out = vec![0; c.decoded as usize];
                assert!(c.decode_into(stored, &mut out, |_, _| Ok(0)).is_err());
            } else {
                assert!(decoded.is_err(), "accepted edit {i}");
            }
        }
    }

    #[test]
    fn rejects_wrong_output_length_and_unsafe_field_offsets() {
        let data = data(Fit::Scalar);
        for sparse in [false, true] {
            for encoding in ENCODINGS {
                let options = Options {
                    layout: Layout { encoding, sparse },
                    ..Default::default()
                };
                let mut file = Vec::new();
                let dir = write(&data, options, raw, &mut file).unwrap();
                let mut a = Archive::open(Cursor::new(&file), 1 << 20).unwrap();
                let good = field(&mut a, 0).unwrap();
                let entry = dir.levels()[0];
                let check = |bytes: &[u8]| entry.check_field(options.layout, bytes);
                check(&good).unwrap();
                // Accept compatible levels and reject mismatched colour or normal
                // settings.
                if !options.layout.verbatim() {
                    let same = |sibling: &[u8]| {
                        let mut check = FieldCheck::new(entry, options.layout).matching(sibling);
                        check.feed(&good).and_then(|()| check.finish())
                    };
                    let sibling = field(&mut a, 2).unwrap();
                    same(&sibling).unwrap();
                    let constant = u32::from(sibling[0]) & CONSTANT != 0;
                    for (byte, bit, breaks) in [
                        (0, CONSTANT as u8, true),
                        (0, NORMALS as u8, true),
                        (4, 1, constant),
                    ] {
                        let mut other = sibling.clone();
                        other[byte] ^= bit;
                        assert_eq!(same(&other).is_err(), breaks);
                    }
                }
                assert!(check(&good[..good.len() - 4]).is_err());
                // Corrupt the first block offset or sparse group pointer.
                let prefix = if options.layout.verbatim() { 0 } else { 4 };
                let mut bad = good.clone();
                bad[(prefix + 2) * 4 + 3] = 0x7f;
                assert!(check(&bad).is_err());
                if prefix != 0 {
                    for word in [0, 2, 3] {
                        let mut bad = good.clone();
                        bad[word * 4] ^= 0x80;
                        assert!(check(&bad).is_err());
                    }
                }
            }
        }
        let c = Chunk {
            offset: 0,
            stored: 4,
            decoded: 8,
            crc: crc32(&[1; 4]),
            codec: Codec::Zstd,
        };
        let mut out = [0; 8];
        for n in [0, 4, 7, 9] {
            assert!(c.decode_into(&[1; 4], &mut out, |_, _| Ok(n)).is_err());
        }
        assert!(c.decode_into(&[1; 4], &mut out, |_, _| Ok(8)).is_ok());
        assert!(c.decode_into(&[1; 4], &mut out[..4], |_, _| Ok(4)).is_err());
        // A manually constructed raw chunk can claim two different sizes.
        let c = Chunk {
            codec: Codec::Raw,
            ..c
        };
        assert!(c.decode_into(&[1; 4], &mut out, never).is_err());
        assert!(c.decode_into(&[1; 4], &mut out[..4], never).is_err());
    }
}
