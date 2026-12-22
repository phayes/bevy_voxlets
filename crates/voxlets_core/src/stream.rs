//! Experimental range-readable container of final GPU records (issue #17).
//!
//! The version, codec and chunk policy are open. Nothing here changes v3.
//!
//! ```text
//! 64-byte header | mip entries, finest first | chunk entries, disk order
//! coarsest field | next finer field, its cut data | ... | finest field, its cut data
//! ```
//!
//! The header states how many bytes hold the directory plus the coarsest mip,
//! so a reader needs one short read and one range read for a usable fallback.
//! Offsets inside a field are relative to that mip, as in [`Plan::encode`].
//! Cut data never shares a chunk with a field. Field chunks can therefore be
//! decoded straight into a buffer that is copied verbatim to the GPU.
//!
//! Checksums cover the *stored* bytes. They are verified before decompression
//! and never need to read back a write-combined upload buffer. They detect
//! accidental corruption and are not a signature.
//!
//! Compression is supplied by the caller. The `zstd` feature adds `frames`.
//!
//! [`Plan::encode`]: super::encoding::Plan::encode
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
/// Read this much first, then call [`head_len`].
pub const HEADER_BYTES: usize = 64;
const LEVEL_BYTES: usize = 17 * 4;
const CHUNK_BYTES: usize = 6 * 4;
const CRC_AT: usize = 56;
/// Bounds the directory allocation at under 1.6 MB.
pub const MAX_CHUNKS: usize = 1 << 16;

// Table k advances a byte through k further zero bytes.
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

/// CRC-32 (IEEE), as used by zip and PNG. Eight bytes per step.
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

/// Zstandard frames for [`write()`] and [`Chunk::decode_into`]. Reuse one
/// instance across chunks to keep its workspace.
#[cfg(feature = "zstd")]
pub mod frames {
    use super::{Error, Result};
    use zstd::{
        bulk,
        zstd_safe::{self, CParameter, DCtx, DParameter, InBuffer, OutBuffer, ResetDirective},
    };

    /// Largest accepted history window, as a power of two. Level 3 uses 2 MiB.
    const WINDOW_LOG: u32 = 22;

    pub struct Encoder(bulk::Compressor<'static>);
    impl Encoder {
        /// High levels are limited to the window that [`Decoder`] accepts.
        pub fn new(level: i32) -> Result<Self> {
            let mut context = bulk::Compressor::new(level)?;
            // Defaults up to level 16 are already within the limit. Leave
            // them alone, since an explicit value could also widen them.
            if level > 16 {
                context.set_parameter(CParameter::WindowLog(WINDOW_LOG))?;
            }
            Ok(Self(context))
        }
        pub fn compress(&mut self, raw: &[u8]) -> Result<Option<Vec<u8>>> {
            Ok(Some(self.0.compress(raw)?))
        }
    }

    // The library would otherwise accept concatenated frames.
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

    pub struct Decoder(DCtx<'static>);
    impl Decoder {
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
        /// Decode exactly one frame that declares exactly `out.len()` bytes.
        /// The output is the only history window.
        pub fn decompress(&mut self, frame: &[u8], out: &mut [u8]) -> Result<usize> {
            check(frame, out.len())?;
            self.reset()?;
            self.0.decompress(out, frame).map_err(failed)
        }
        /// Decode one frame of `len` bytes through `scratch`, passing on each
        /// full scratch buffer and then the rest. The destination is never
        /// read, so it may be write-only memory. History stays inside the
        /// workspace and is limited to 4 MiB for any frame size. `sink` also
        /// receives [`Self::heap_bytes`], which is at its peak by then.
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
            // Zero once the frame has ended and all output is flushed.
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
            // Consume a checksum or an empty last block.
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
        /// Current workspace, including any history window.
        pub fn heap_bytes(&self) -> usize {
            self.0.sizeof()
        }
    }
}

/// The GPU record format shared by every mip in one file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub encoding: Encoding,
    pub sparse: bool,
}

impl Layout {
    // File values. Never renumber them, whatever order the enum uses.
    fn tag(self) -> u32 {
        let encoding = match self.encoding {
            Encoding::Original => 0,
            Encoding::Lossless => 1,
            Encoding::HalfRate => 2,
            Encoding::Normals8 => 3,
            Encoding::Compact => 4,
        };
        encoding | (u32::from(self.sparse) << 8)
    }
    fn from_tag(tag: u32) -> Result<Self> {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Codec {
    Raw = 0,
    /// One complete, independent Zstandard frame.
    Zstd = 1,
}

/// An independently readable and decodable range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    /// Absolute position in the file.
    pub offset: u64,
    pub stored: u32,
    pub decoded: u32,
    /// CRC-32 of the stored bytes.
    pub crc: u32,
    pub codec: Codec,
}

impl Chunk {
    /// Check the lengths and checksum of the stored bytes.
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
    /// Verify the stored bytes, then write exactly `decoded` bytes to `out`.
    /// `decompress` returns its output length. It must fail rather than
    /// exceed `out`, and must reject trailing input. On an error `out` may
    /// be partially written and must not be published.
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

/// Everything needed for selection, culling and admission of one mip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelEntry {
    pub grid: Grid,
    pub fit: Fit,
    /// Outermost occupied cell faces. `None` for an empty mip.
    pub bounds: Option<(Vec3, Vec3)>,
    /// Occupied cells.
    pub occupied: u32,
    /// Size of the relocatable GPU field, excluding cut data.
    pub field_bytes: u32,
    field_chunks: u32,
    first_chunk: usize,
}

impl LevelEntry {
    fn blocks(&self) -> usize {
        self.grid.cells() as usize / 64
    }

    /// Size of the same mip in the v3 record layout.
    pub fn original_bytes(&self) -> usize {
        4 * (self.blocks() * 3 + self.occupied as usize * self.fit.stride())
    }

    /// [`FieldCheck`] for a field that is already contiguous.
    pub fn check_field(&self, layout: Layout, bytes: &[u8]) -> Result<()> {
        let mut check = FieldCheck::new(*self, layout);
        check.feed(bytes)?;
        check.finish()
    }

    /// Coordinates of every occupied cell in a decoded field of this mip, in
    /// [`Grid::index`] order. Fails if [`Self::check_field`] would.
    pub fn occupied_cells(&self, layout: Layout, field: &[u8]) -> Result<Vec<UVec3>> {
        self.check_field(layout, field)?;
        let word = |i: usize| u32::from_le_bytes(field.as_chunks::<4>().0[i]);
        let row = |at: usize| [word(at), word(at + 1), word(at + 2)];
        let start = if layout.verbatim() { 0 } else { 4 };
        let dims = self.grid.dims / 4;

        // A flat directory has one row per block.
        if start == 0 || word(0) & GROUPS == 0 {
            let blocks = (0..self.blocks()).map(|i| {
                let [lo, hi, _] = row(start + 3 * i);
                (i as u32, [lo, hi])
            });
            return Ok(cells_in(self.grid, blocks));
        }

        // A sparse directory groups up to 4³ blocks. Each group's mask says
        // which of them have a row, starting at the word in its third entry.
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

/// Check every offset the traversal shader follows, before publication.
///
/// Feed decoded bytes in field order. Chunks may arrive in different upload
/// buffers, so nothing ever has to assemble the whole mip. Only the header
/// and block directory are read back. Material values are not inspected.
#[derive(Clone, Copy, Debug)]
pub struct FieldCheck {
    entry: LevelEntry,
    layout: Layout,
    // All positions are in words from the start of the field.
    at: usize,
    header: [u32; 4],
    prefix: usize,
    end: usize,
    row: [u32; 3],
    // Blocks per axis divided by four, or zero for a flat directory.
    groups: UVec3,
    // Next block row expected by a group.
    cursor: usize,
    total: u32,
    // First two header words of another mip in the same file.
    sibling: Option<[u32; 2]>,
}

impl FieldCheck {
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
            sibling: None,
        }
    }

    /// Also require the same constant colour and normal format as `field`, a
    /// checked mip of the same file. A cut can draw cells from two mips and
    /// reads both properties from the finer one.
    pub fn matching(self, field: &[u8]) -> Self {
        let words = field.as_chunks::<4>().0;
        let sibling = match words {
            [code, color, ..] if self.prefix > 0 => Some([*code, *color].map(u32::from_le_bytes)),
            _ => None,
        };
        Self { sibling, ..self }
    }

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

    /// Call once after the last byte. Only then may the mip be drawn.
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
            // Flat directories store the running rank of each block.
            if value != self.total {
                return Err(Error::Invalid("field block offset"));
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
            // Ranks follow the global block order, not the group order.
            return Err(Error::Invalid("field block"));
        }
        // At most 64 per block, and blocks are bounded by the grid.
        self.total += n;
        Ok(())
    }
}

/// Per-region substitution data between a mip and its parent. Together with a
/// tolerance this is enough to build a cut table without either field.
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
    /// Whether any (fine, parent) cell exists in this region.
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

/// Validated metadata for one file.
#[derive(Clone, Debug, PartialEq)]
pub struct Directory {
    source: [u8; 32],
    layout: Layout,
    levels: Vec<LevelEntry>,
    // Disk order, coarsest mip first. Cut data follows its fine field.
    chunks: Vec<Chunk>,
}

fn directory_len(levels: usize, chunks: usize) -> usize {
    HEADER_BYTES + levels * LEVEL_BYTES + chunks * CHUNK_BYTES
}

fn header_word(header: &[u8; HEADER_BYTES], i: usize) -> u32 {
    let at = 40 + i * 4;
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

/// Bytes from the start of the file through the coarsest mip. This comes from
/// an unverified header, so compare it with a budget before allocating.
pub fn head_len(header: &[u8; HEADER_BYTES]) -> Result<u64> {
    let (levels, chunks) = counts(header)?;
    Ok(directory_len(levels, chunks) as u64 + u64::from(header_word(header, 3)))
}

impl Directory {
    pub fn source_hash(&self) -> [u8; 32] {
        self.source
    }
    pub fn layout(&self) -> Layout {
        self.layout
    }
    /// Finest to coarsest, as in [`Voxels::levels`].
    pub fn levels(&self) -> &[LevelEntry] {
        &self.levels
    }
    /// Concatenated decoded chunks form the GPU field of this mip.
    pub fn field_chunks(&self, level: usize) -> &[Chunk] {
        let l = &self.levels[level];
        &self.chunks[l.first_chunk..l.first_chunk + l.field_chunks as usize]
    }
    /// Separate CPU-side data for substituting the parent of this mip.
    pub fn cut_chunk(&self, level: usize) -> Option<&Chunk> {
        let l = &self.levels[level];
        (level + 1 < self.levels.len())
            .then(|| &self.chunks[l.first_chunk + l.field_chunks as usize])
    }
    /// One contiguous file range covering the field of this mip.
    pub fn field_range(&self, level: usize) -> Range<u64> {
        let chunks = self.field_chunks(level);
        let last = chunks[chunks.len() - 1];
        chunks[0].offset..last.offset + u64::from(last.stored)
    }
    /// Decode the bytes of [`Self::cut_chunk`]. `level` must have a parent.
    pub fn decode_cuts(&self, level: usize, bytes: &[u8]) -> Result<Cuts> {
        let parent = self
            .levels
            .get(level + 1)
            .ok_or(Error::Invalid("mip has no parent"))?;
        Cuts::decode(parent.blocks(), bytes)
    }
    /// Heap capacity of the metadata, excluding allocator overhead.
    pub fn heap_bytes(&self) -> usize {
        self.levels.capacity() * size_of::<LevelEntry>()
            + self.chunks.capacity() * size_of::<Chunk>()
    }
    pub fn directory_len(&self) -> usize {
        directory_len(self.levels.len(), self.chunks.len())
    }
    /// End of the coarsest mip. Reading `0..head_len` gives the fallback.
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
            0, // checksum, filled in below
            0,
        ]);
        for l in &self.levels {
            put(&l.grid.lower.to_array().map(f32::to_bits));
            put(&[l.grid.edge.to_bits()]);
            put(&l.grid.dims.to_array());
            put(&[match l.fit {
                Fit::Scalar => 0,
                Fit::Directional => 1,
            }]);
            let (lo, hi) = l.bounds.unwrap_or_default();
            put(&lo.to_array().map(f32::to_bits));
            put(&hi.to_array().map(f32::to_bits));
            put(&[l.occupied, l.field_bytes, l.field_chunks]);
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

    /// Accepts a prefix of the file holding at least the whole directory.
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
        let mut source = [0; 32];
        source.copy_from_slice(&header[8..40]);
        let layout = Layout::from_tag(header_word(header, 2))?;

        // The exact length was checked above, so fixed-size records cannot run out.
        let words: Vec<u32> = head[HEADER_BYTES..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let (level_words, chunk_words) = words.split_at(level_count * LEVEL_BYTES / 4);
        let mut levels = Vec::with_capacity(level_count);
        for w in level_words.as_chunks::<{ LEVEL_BYTES / 4 }>().0 {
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
            levels.push(LevelEntry {
                grid,
                fit,
                bounds: (occupied != 0).then_some((lo, hi)),
                occupied,
                field_bytes: w[15],
                field_chunks: w[16],
                first_chunk: 0,
            });
        }
        if levels
            .windows(2)
            .any(|p| p[1].grid != cluster_grid(p[0].grid) || p[0].fit != p[1].fit)
        {
            return Err(Error::Invalid("expected aligned 2:1 mip levels"));
        }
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

        // Contiguous ranges in one fixed order leave no room for overlaps,
        // gaps or offsets back into the directory.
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
            // Admission relies on this bound, even for a file with a valid checksum.
            let most = 4 * (4 + l.blocks() as u64 * 3 + u64::from(l.occupied) * 6);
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

/// Packaging policy. Experimental until the streaming measurements are in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub layout: Layout,
    /// Decoded bytes per field chunk. `None` keeps a whole mip together.
    pub chunk_bytes: Option<u32>,
    /// Leave the coarsest mip uncompressed. Clear it for the fully
    /// compressed control.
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

/// Package an asset. `compress` returns one Zstandard frame, or `None` to
/// keep a chunk raw. A frame that saves nothing is also stored raw.
///
/// Readers accept only a frame that declares its decompressed size and uses a
/// window of at most 4 MiB. This function does not check either. The `zstd`
/// feature's `frames::Encoder` always meets both.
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
    // Sizes are known before encoding. Refuse a file the reader would refuse
    // before compressing any of it.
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
    // Never emit a file the reader would refuse.
    let directory = Directory::decode(&bytes)?;
    out.write_all(&bytes)?;
    out.write_all(&payload)?;
    Ok(directory)
}

/// Blocking range reader for tools and tests. Holds the stored head only.
/// A runtime can use [`Directory`] and [`Chunk::decode_into`] directly.
pub struct Archive<R> {
    reader: R,
    directory: Directory,
    head: Vec<u8>,
    limit: usize,
    bytes_read: u64,
}

impl<R: Read + Seek> Archive<R> {
    /// Read the directory and coarsest mip, and nothing after them. `limit`
    /// is the largest single allocation made for this file. It applies to
    /// this read, to each stored chunk and to decoded cut data. Decoded
    /// fields go to a buffer of the caller.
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

    /// Decode a field into `out` in its final GPU layout and check it. The
    /// coarsest mip needs no further I/O. Do not publish `out` after an error.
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

    /// `None` for the coarsest mip, which has no parent.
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
            [7; 32],
            vec![
                level(fine, &[0, 31, 32, 63, 65, n - 17, n - 1]),
                level(mid, &[0, 9, mid.cells() - 1]),
                level(coarse, &[0, 1]),
            ],
        )
        .unwrap()
    }

    // Stand-in codec. Word runs exercise sizes and errors without a dependency.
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
        // Every split between the eight-byte loop and the tail.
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
        // Reject wrong sizes, truncation, trailing data and a second frame.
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
        // A failure must not poison the next chunk.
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
                // The first call must already see the full workspace.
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
        // Stopping early must not poison the next frame.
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

        // The workspace holds the window, not the whole mip.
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
        // Larger than the limit, so an uncapped window would be declared.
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
            [0; 32],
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
            // A region spans one 4³ parent block, or 8³ fine cells.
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
        // The stall is not sticky. Refinement continues with the same archive.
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
                // An incompressible frame is legal metadata. The decoder
                // still has to produce exactly the declared bytes.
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
                // Another mip of the same file agrees. A changed colour or
                // normal format in it does not.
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
                // Break the first directory rank or group pointer.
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
        // Callers can build a raw chunk whose lengths disagree.
        let c = Chunk {
            codec: Codec::Raw,
            ..c
        };
        assert!(c.decode_into(&[1; 4], &mut out, never).is_err());
        assert!(c.decode_into(&[1; 4], &mut out[..4], never).is_err());
    }
}
