//! Bakes meshes into voxels and draws them with any wgpu renderer.
//!
//! [`Voxels`] holds the same model at several voxel sizes and can be saved to a `.voxlets`
//! file. Distance uses object-space units and extinction uses their inverse.
#[cfg(feature = "bake")]
pub mod bake;
mod clusters;
#[cfg(feature = "gpu")]
pub mod draw;
pub mod encoding;
pub mod stream;
pub mod tiles;
pub use clusters::cluster_grid;
use glam::{UVec3, Vec3};
use half::f16;
use std::io::{Cursor, Read, Write};
use thiserror::Error;

wesl_core::wesl_pkg!(pub voxlets);

/// Compute shader that groups triangles into a tree for faster ray searches.
pub const TREE: &str = include_str!(concat!(env!("OUT_DIR"), "/tree.wgsl"));
/// Sorts items by key. Use `nibe_gpu::plan::SortPlan` to schedule the dispatches.
pub const SORT: &str = include_str!(concat!(env!("OUT_DIR"), "/sort.wgsl"));
/// Use the first value as the workgroup size for planning and the second as
/// pipeline constants for [`SORT`].
pub const SORT_CONSTANTS: (u32, &[(&str, f64)]) =
    include!(concat!(env!("OUT_DIR"), "/sort_constants.rs"));
/// Packs baked voxels for drawing.
pub const FIELD: &str = include_str!(concat!(env!("OUT_DIR"), "/field.wgsl"));
/// Converts a packed voxel field to a more compact format.
pub const ENCODE: &str = include_str!(concat!(env!("OUT_DIR"), "/encode.wgsl"));
/// Baking shader that searches a tree built by [`TREE`] to find triangle hits.
pub const BAKE: &str = include_str!(concat!(env!("OUT_DIR"), "/bake.wgsl"));
/// Baking shader that uses hardware ray queries to find triangle hits.
pub const BAKE_RAYS: &str = include_str!(concat!(env!("OUT_DIR"), "/bake_rays.wgsl"));
/// Chooses a voxel size for every part. Run `fill` for a camera and each of its shadow maps
/// to list the voxels to draw.
pub const LEVELS: &str = include_str!(concat!(env!("OUT_DIR"), "/levels.wgsl"));

const MAGIC: &[u8; 8] = b"VOXLETS\x01";
pub const MAX_LEVELS: usize = 32;
pub const MAX_CELLS: u32 = 1 << 26;

#[derive(Debug, Error)]
pub enum Error {
    #[error("invalid or unsupported voxlet asset: {0}")]
    Invalid(&'static str),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}
type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(rename_all = "snake_case")
)]
pub enum Fit {
    Scalar = 0,
    Directional = 1,
}
impl Fit {
    pub fn stride(self) -> usize {
        5 + self as usize
    }
}

/// Grid aligned to four-cell blocks, including empty padding on its upper side.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Grid {
    pub lower: Vec3,
    pub edge: f32,
    pub dims: UVec3,
}
impl Grid {
    pub fn covering(lo: Vec3, hi: Vec3, edge: f32) -> Result<Self> {
        if !lo.is_finite() || !hi.is_finite() || lo.cmpgt(hi).any() {
            return Err(Error::Invalid("invalid bounds"));
        }
        // Avoid dropping a zero-thickness card or a surface on the upper face.
        let lower = lo - Vec3::splat(0.5 * edge);
        let blocks = ((hi - lower) / (4. * edge)).floor() + Vec3::ONE;
        if !blocks.is_finite() || blocks.max_element() > (MAX_CELLS / 64) as f32 {
            return Err(Error::Invalid("grid size"));
        }
        let grid = Self {
            lower,
            edge,
            dims: blocks.as_uvec3() * 4,
        };
        grid.validate()?;
        Ok(grid)
    }
    pub fn upper(self) -> Vec3 {
        self.lower + self.edge * self.dims.as_vec3()
    }
    pub fn validate(self) -> Result<()> {
        if self.dims.min_element() == 0
            || self.dims % 4 != UVec3::ZERO
            || self
                .dims
                .x
                .checked_mul(self.dims.y)
                .and_then(|v| v.checked_mul(self.dims.z))
                .is_none_or(|n| n > MAX_CELLS)
            || !self.edge.is_finite()
            || self.edge <= 0.
            || !self.lower.is_finite()
            || !self.upper().is_finite()
            || !self.upper().cmpgt(self.lower).all()
        {
            return Err(Error::Invalid("grid size, origin or spacing"));
        }
        Ok(())
    }
    pub fn cells(self) -> u32 {
        self.dims.element_product()
    }
    /// Linear order within each 4³ block, then linear order across blocks.
    pub fn index(self, c: UVec3) -> u32 {
        let b = c / 4;
        let d = self.dims / 4;
        (b.x + d.x * (b.y + d.y * b.z)) * 64 + (c.x % 4) + 4 * (c.y % 4) + 16 * (c.z % 4)
    }
    pub fn coords(self, index: u32) -> UVec3 {
        let d = self.dims / 4;
        let b = index / 64;
        let base = UVec3::new(b % d.x, b / d.x % d.y, b / d.x / d.y) * 4;
        base + UVec3::new(index % 4, index / 4 % 4, index / 16 % 4)
    }
}

/// Convert each block's two 32-bit occupancy masks to grid coordinates, starting with
/// the low bits.
fn cells_in(grid: Grid, blocks: impl Iterator<Item = (u32, [u32; 2])>) -> Vec<UVec3> {
    let mut out = vec![];
    for (block, [lo, hi]) in blocks {
        let mut mask = u64::from(lo) | u64::from(hi) << 32;
        while mask != 0 {
            out.push(grid.coords(block * 64 + mask.trailing_zeros()));
            mask &= mask - 1;
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct Level {
    grid: Grid,
    fit: Fit,
    words: Vec<u32>,
}

fn pair(x: u32) -> [f32; 2] {
    [x as u16, (x >> 16) as u16].map(|v| f16::from_bits(v).to_f32())
}
fn valid_record(r: &[u32], fit: Fit) -> bool {
    let [a, b] = pair(r[1]);
    let [c, e] = pair(r[2]);
    let [f, g] = pair(r[3]);
    if ![a, b, c, e, f, g]
        .into_iter()
        .all(|v| v.is_finite() && v.abs() <= 2.)
        || a <= 0.
        || e <= 0.
        || g <= 0.
    {
        return false;
    }
    match fit {
        Fit::Scalar => {
            let k = f32::from_bits(r[4]);
            k.is_finite() && k > 0.
        }
        Fit::Directional => {
            let [x, y] = pair(r[4]);
            let z = pair(r[5])[0];
            [x, y, z].into_iter().all(|v| v.is_finite() && v >= 0.) && x + y + z > 0.
        }
    }
}
impl Level {
    /// The caller emits only nonempty cells in strictly increasing Grid::index order.
    pub fn pack(
        grid: Grid,
        fit: Fit,
        cells: impl IntoIterator<Item = (u32, [u32; 6])>,
    ) -> Result<Self> {
        grid.validate()?;
        let mut words = vec![0; grid.cells() as usize / 64 * 3];
        let mut previous = None;
        for (idx, record) in cells {
            if idx >= grid.cells()
                || previous.is_some_and(|p| p >= idx)
                || !valid_record(&record, fit)
            {
                return Err(Error::Invalid("unsorted, unrepresentable or invalid cell"));
            }
            previous = Some(idx);
            words[(idx / 64 * 3 + idx / 32 % 2) as usize] |= 1 << (idx % 32);
            words.extend_from_slice(&record[..fit.stride()]);
        }
        let mut off = 0;
        for block in words[..grid.cells() as usize / 64 * 3]
            .as_chunks_mut::<3>()
            .0
        {
            block[2] = off;
            off += block[0].count_ones() + block[1].count_ones();
        }
        Ok(Self { grid, fit, words })
    }
    /// Rebuilds a level from [`Level::words`] and its original grid and fit.
    /// Returns an error if the grid or the resulting level is invalid.
    pub fn from_words(grid: Grid, fit: Fit, words: Vec<u32>) -> Result<Self> {
        grid.validate()?;
        let level = Self { grid, fit, words };
        level.validate()?;
        Ok(level)
    }
    pub fn grid(&self) -> Grid {
        self.grid
    }
    pub fn fit(&self) -> Fit {
        self.fit
    }
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    pub fn byte_len(&self) -> usize {
        self.words.len() * 4
    }
    pub fn occupied(&self) -> usize {
        (self.words.len() - self.header()) / self.fit.stride()
    }
    /// Return occupied cell coordinates in ascending [`Grid::index`] order.
    pub fn occupied_cells(&self) -> Vec<UVec3> {
        let blocks = self.words[..self.header()].as_chunks::<3>().0;
        cells_in(self.grid, (0..).zip(blocks.iter().map(|b| [b[0], b[1]])))
    }
    fn header(&self) -> usize {
        self.grid.cells() as usize / 64 * 3
    }
    pub fn record(&self, c: UVec3) -> Option<&[u32]> {
        if c.cmpge(self.grid.dims).any() {
            return None;
        }
        let idx = self.grid.index(c) as usize;
        let h = &self.words[idx / 64 * 3..];
        let mask = u64::from(h[0]) | u64::from(h[1]) << 32;
        let bit = 1u64 << (idx % 64);
        if mask & bit == 0 {
            return None;
        }
        let stride = self.fit.stride();
        let start = self.header() + (h[2] + (mask & (bit - 1)).count_ones()) as usize * stride;
        Some(&self.words[start..start + stride])
    }
    pub fn rate(&self, c: UVec3, unit_dir: Vec3) -> f32 {
        let Some(r) = self.record(c) else { return 0. };
        if self.fit == Fit::Scalar {
            return f32::from_bits(r[4]);
        }
        let [x, y] = pair(r[4]);
        (Vec3::new(x, y, pair(r[5])[0]) * unit_dir).length()
    }
    fn validate(&self) -> Result<()> {
        let header = self.header();
        if self.words.len() < header {
            return Err(Error::Invalid("short block table"));
        }
        let mut count = 0;
        for h in self.words[..header].as_chunks::<3>().0 {
            if h[2] != count {
                return Err(Error::Invalid("bad block offset"));
            }
            count += h[0].count_ones() + h[1].count_ones();
        }
        if self.words.len() != header + count as usize * self.fit.stride()
            || !self.words[header..]
                .chunks_exact(self.fit.stride())
                .all(|r| valid_record(r, self.fit))
        {
            return Err(Error::Invalid("invalid payload"));
        }
        Ok(())
    }
}

/// A finest-to-coarsest chain with one shared origin. Adjacent levels
/// have a 2:1 edge ratio. Only the upper faces may acquire extra padding.
#[derive(Clone, Debug, PartialEq)]
pub struct Voxels {
    source: [u8; 16],
    levels: Vec<Level>,
    errors: Vec<Vec<f32>>,
}
impl Voxels {
    /// Hand-authored fields without an error model never permit a local
    /// substitution. Whole-level selection still works as usual.
    pub fn exact(source: [u8; 16], levels: Vec<Level>) -> Result<Self> {
        let errors = levels
            .iter()
            .skip(1)
            .map(|parent| vec![f32::MAX; parent.grid().cells() as usize / 64])
            .collect();
        Self::from_calibrated(source, levels, errors)
    }

    /// Forgets the error model, as if the field came from [`Self::exact`].
    pub fn into_exact(self) -> Self {
        let mut exact = self;
        exact
            .errors
            .iter_mut()
            .flatten()
            .for_each(|e| *e = f32::MAX);
        exact
    }

    /// One error per 8³ region for each adjacent pair. The coarsest level
    /// has no parent and no errors.
    pub fn from_calibrated(
        source: [u8; 16],
        levels: Vec<Level>,
        errors: Vec<Vec<f32>>,
    ) -> Result<Self> {
        if levels.is_empty()
            || levels.len() > MAX_LEVELS
            || levels.len() - 1 != errors.len()
            || levels.windows(2).zip(&errors).any(|(pair, e)| {
                let [fine, parent] = [&pair[0], &pair[1]];
                parent.grid() != cluster_grid(fine.grid())
                    || fine.fit() != parent.fit()
                    || e.len() != parent.grid().cells() as usize / 64
                    || e.iter().any(|v| !v.is_finite() || *v < 0.)
            })
        {
            return Err(Error::Invalid(
                "expected aligned 2:1 mip levels and one error per parent block",
            ));
        }
        Ok(Self {
            source,
            levels,
            errors,
        })
    }

    /// The returned parent is also the next ordinary render level.
    pub fn cluster(&self, level: usize) -> Option<(&Level, &[f32])> {
        self.errors
            .get(level)
            .map(|e| (&self.levels[level + 1], e.as_slice()))
    }
    /// Capacity of the decoded CPU vectors, including level and score
    /// descriptors. Excludes the inline Voxels value and allocator overhead.
    pub fn heap_bytes(&self) -> usize {
        self.levels.capacity() * size_of::<Level>()
            + self.errors.capacity() * size_of::<Vec<f32>>()
            + self
                .levels
                .iter()
                .map(|l| l.words.capacity() * size_of::<u32>())
                .sum::<usize>()
            + self
                .errors
                .iter()
                .map(|v| v.capacity() * size_of::<f32>())
                .sum::<usize>()
    }

    pub fn source_hash(&self) -> [u8; 16] {
        self.source
    }
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }
    pub fn write(&self, mut out: impl Write) -> Result<()> {
        out.write_all(MAGIC)?;
        out.write_all(&self.source)?;
        out.write_all(&(self.levels.len() as u32).to_le_bytes())?;
        for l in &self.levels {
            let g = l.grid;
            for x in g
                .lower
                .to_array()
                .map(f32::to_bits)
                .into_iter()
                .chain([g.edge.to_bits()])
                .chain(g.dims.to_array())
                .chain([l.fit as u32, l.words.len() as u32])
            {
                out.write_all(&x.to_le_bytes())?;
            }
        }
        for l in &self.levels {
            for x in &l.words {
                out.write_all(&x.to_le_bytes())?;
            }
        }
        for error in self.errors.iter().flatten() {
            out.write_all(&error.to_le_bytes())?;
        }
        Ok(())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut r = Cursor::new(bytes);
        let mut tag = [0; 8];
        r.read_exact(&mut tag)?;
        if &tag != MAGIC {
            return Err(Error::Invalid("magic or version"));
        }
        let mut source = [0; 16];
        r.read_exact(&mut source)?;
        let mut u = || -> Result<u32> {
            let mut word = [0; 4];
            r.read_exact(&mut word)?;
            Ok(u32::from_le_bytes(word))
        };
        let n = u()? as usize;
        if !(1..=MAX_LEVELS).contains(&n) {
            return Err(Error::Invalid("level count"));
        }
        let mut entries = Vec::with_capacity(n);
        for _ in 0..n {
            let grid = Grid {
                lower: Vec3::from_array([u()?, u()?, u()?].map(f32::from_bits)),
                edge: f32::from_bits(u()?),
                dims: UVec3::new(u()?, u()?, u()?),
            };
            grid.validate()?;
            let fit = match u()? {
                0 => Fit::Scalar,
                1 => Fit::Directional,
                _ => return Err(Error::Invalid("unknown fit")),
            };
            entries.push((grid, fit, u()? as usize));
        }
        let mut rest = &bytes[r.position() as usize..];
        let mut levels = Vec::with_capacity(n);
        let mut errors = Vec::with_capacity(n - 1);
        let mut words = |len: usize| -> Result<Vec<u32>> {
            if len > rest.len() / 4 {
                return Err(Error::Invalid("payload length"));
            }
            let (bytes, tail) = rest.split_at(len * 4);
            rest = tail;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect())
        };
        for (grid, fit, len) in entries {
            if len > grid.cells() as usize * 7 {
                return Err(Error::Invalid("payload length"));
            }
            levels.push(Level::from_words(grid, fit, words(len)?)?);
        }
        for parent in levels.iter().skip(1) {
            errors.push(
                words(parent.grid().cells() as usize / 64)?
                    .into_iter()
                    .map(f32::from_bits)
                    .collect(),
            );
        }
        if !rest.is_empty() {
            return Err(Error::Invalid("trailing data"));
        }
        Self::from_calibrated(source, levels, errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_validate() {
        for source in [TREE, SORT, FIELD, ENCODE, BAKE, BAKE_RAYS, LEVELS] {
            let shader = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            let flags = naga::valid::ValidationFlags::all();
            naga::valid::Validator::new(flags, naga::valid::Capabilities::RAY_QUERY)
                .validate(&shader)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        }
    }
    fn word(rate: f32) -> [u32; 6] {
        [
            0x112233,
            0x00003c00,
            0x3c000000,
            0x3c000000,
            rate.to_bits(),
            0,
        ]
    }
    #[test]
    fn sparse_rank_crosses_both_words_and_empty_blocks() {
        let g = Grid {
            dims: UVec3::new(16, 8, 4),
            edge: 0.5,
            lower: Vec3::new(-1., -2., 0.),
        };
        let ids = [0, 2, 31, 32, 34, 63, 128, 255, 511];
        let l = Level::pack(g, Fit::Scalar, ids.map(|i| (i, word((i + 1) as f32)))).unwrap();
        assert_eq!(l.occupied(), ids.len());
        assert_eq!(l.byte_len(), 8 * 12 + 9 * 20);
        for idx in 0..512 {
            let c = g.coords(idx);
            assert_eq!(g.index(c), idx);
            assert_eq!(
                l.rate(c, Vec3::Z),
                if ids.contains(&idx) {
                    (idx + 1) as f32
                } else {
                    0.
                }
            );
        }
        assert_eq!(l.rate(UVec3::new(16, 0, 0), Vec3::X), 0.);
        assert_eq!(l.record(UVec3::new(3, 3, 1)).unwrap()[4], 32f32.to_bits());
        assert!(Level::pack(g, Fit::Scalar, [(1, word(1.)), (1, word(2.))]).is_err());
    }
    #[test]
    fn rejects_invalid_size_and_nonphysical_values() {
        let g = Grid::covering(Vec3::ZERO, Vec3::X, 0.25).unwrap();
        for rate in [0., -0.1, f32::INFINITY, f32::NAN] {
            assert!(Level::pack(g, Fit::Scalar, [(0, word(rate))]).is_err());
        }
        let mut bad = word(1.);
        bad[1] = 0x0000_7c00;
        assert!(Level::pack(g, Fit::Scalar, [(0, bad)]).is_err());
        assert!(Level::pack(g, Fit::Scalar, [(g.cells(), word(1.))]).is_err());
        assert!(
            Grid {
                dims: UVec3::splat(u32::MAX - 3),
                ..g
            }
            .validate()
            .is_err()
        );
        assert!(Grid::covering(Vec3::ZERO, Vec3::ONE, 0.).is_err());
        assert!(Grid::covering(Vec3::ZERO, Vec3::ONE, 1e-10).is_err());
    }
}
