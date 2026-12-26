//! What a file says about each size of voxels, and the checks that its data agrees.
use crate::voxels::{
    Error, Fit, Grid, Result, cluster_grid,
    encoding::{CONSTANT, Encoding, HALF, NORMALS},
};
use glam::{UVec3, Vec3};

/// Grid, bounds and size in memory of one level of voxels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelEntry {
    pub grid: Grid,
    pub fit: Fit,
    /// Bounds along the outer faces of occupied cells, or `None` if the level is
    /// empty.
    pub bounds: Option<(Vec3, Vec3)>,
    /// Number of cells that contain voxel data.
    pub occupied: u32,
    /// Bytes that the voxels need on the GPU.
    pub field_bytes: u32,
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
        Ok(Self {
            grid,
            fit,
            bounds: (occupied != 0).then_some((lo, hi)),
            occupied,
            field_bytes: w[15],
        })
    }

    /// The largest size that voxels can have with this grid and number of occupied cells.
    pub(crate) fn most_bytes(&self) -> u64 {
        4 * (4 + self.blocks() as u64 * 3 + u64::from(self.occupied) * 6)
    }

    fn blocks(&self) -> usize {
        self.grid.cells() as usize / 64
    }
}

/// Checks voxels before they are drawn, piece by piece.
///
/// Feed the pieces in order and call [`Self::finish`] after the last one. The check covers
/// everything that tells the shaders where to read. It doesn't look at colours, shading values
/// or densities.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FieldCheck {
    entry: LevelEntry,
    encoding: Encoding,
    // Measure positions in 32-bit words from the field's start.
    at: usize,
    header: [u32; 4],
    prefix: usize,
    end: usize,
    row: [u32; 3],
    total: u32,
    // First and last occupied cells along each axis.
    low: UVec3,
    high: UVec3,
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
    pub fn new(entry: LevelEntry, encoding: Encoding) -> Self {
        let prefix = match encoding {
            Encoding::Original => 0,
            Encoding::Compact => 4,
        };
        Self {
            entry,
            encoding,
            at: 0,
            header: [0; 4],
            prefix,
            end: prefix + entry.blocks() * 3,
            row: [0; 3],
            total: 0,
            low: UVec3::MAX,
            high: UVec3::ZERO,
        }
    }

    /// Supply the next piece in field order. Each piece must contain whole four-byte
    /// words. Misaligned input, excess bytes and invalid headers or block rows
    /// return errors.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<()> {
        let (words, tail) = bytes.as_chunks::<4>();
        if !tail.is_empty() || self.at + words.len() > self.entry.field_bytes as usize / 4 {
            return Err(Error::Invalid("field length"));
        }
        let last = self.at + words.len();
        for word in words {
            if self.at >= self.end {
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

    /// Complete validation after the last piece. A missing byte, incorrect size, wrong bounds
    /// or wrong number of occupied cells returns an error.
    pub fn finish(self) -> Result<()> {
        let words = self.entry.field_bytes as usize / 4;
        if self.at != words || words < self.end {
            return Err(Error::Invalid("field length"));
        }
        if self.total != self.entry.occupied {
            return Err(Error::Invalid("field occupancy"));
        }
        if self.encoding == Encoding::Original
            && words != self.end + self.records() * self.entry.fit.stride()
        {
            return Err(Error::Invalid("field size"));
        }
        let grid = self.entry.grid;
        let place = |cell: UVec3| grid.lower + cell.as_vec3() * grid.edge;
        let found = (self.total != 0).then(|| (place(self.low), place(self.high + 1)));
        if found != self.entry.bounds {
            return Err(Error::Invalid("field bounds"));
        }
        Ok(())
    }

    fn records(&self) -> usize {
        self.entry.occupied as usize
    }

    /// Checks the header words of compact voxels.
    fn start(&mut self) -> Result<()> {
        let [code, _, payload, end] = self.header;
        let has = |bit: u32| code & bit != 0;
        if code & 255 & !(CONSTANT | NORMALS | HALF) != 0
            || (has(HALF) && self.entry.fit != Fit::Scalar)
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
            || end != self.end
            || payload != end + rates
            || self.entry.field_bytes as usize / 4 != payload + stride * self.records()
        {
            return Err(Error::Invalid("field header"));
        }
        Ok(())
    }

    fn block(&mut self, index: usize) -> Result<()> {
        // Rows with voxels record how many come before them. Empty ones say how far rays
        // can jump in each of eight directions, which is at least one block.
        let [lo, hi, value] = self.row;
        let n = lo.count_ones() + hi.count_ones();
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
        self.total += n;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        StoredVoxels,
        voxels::{Level, Voxels},
    };

    /// The same voxels in both encodings, with the data of the finest size.
    fn samples(fit: Fit) -> [(LevelEntry, Encoding, Vec<u32>); 2] {
        let fine = Grid {
            dims: UVec3::new(36, 20, 28),
            lower: Vec3::splat(-1.),
            edge: 0.125,
        };
        let mut record = [0x123456, 0xb0003c00, 0x38003000, 0x3400b100, 0x3fa00000, 0];
        if fit == Fit::Directional {
            record[4] = 0x40004000;
            record[5] = 0x3c00;
        }
        let n = fine.cells();
        let level =
            |grid, ids: &[u32]| Level::pack(grid, fit, ids.iter().map(|&i| (i, record))).unwrap();
        let levels = vec![
            level(fine, &[0, 31, 32, 63, 65, n - 17, n - 1]),
            level(cluster_grid(fine), &[0, 9]),
        ];
        let voxels = Voxels::new([7; 16], levels).unwrap();
        [false, true].map(|compact| {
            let stored = StoredVoxels::new(&voxels, compact);
            let level = &stored.levels()[0];
            assert_eq!(level.packed(), compact);
            (level.entry, level.encoding, level.words().unwrap().to_vec())
        })
    }

    fn check(entry: LevelEntry, encoding: Encoding, words: &[u32]) -> Result<()> {
        let mut check = FieldCheck::new(entry, encoding);
        check.feed(bytemuck::cast_slice(words))?;
        check.finish()
    }

    #[test]
    fn incremental_check_agrees_at_every_split() {
        for (entry, encoding, words) in [Fit::Scalar, Fit::Directional].map(samples).concat() {
            let bytes: &[u8] = bytemuck::cast_slice(&words);
            for cut in (0..=bytes.len()).step_by(4) {
                let mut check = FieldCheck::new(entry, encoding);
                check.feed(&bytes[..cut]).unwrap();
                assert_eq!(check.finish().is_ok(), cut == bytes.len());
                check.feed(&bytes[cut..]).unwrap();
                check.finish().unwrap();
                assert!(check.feed(&[0; 4]).is_err());
            }
        }
    }

    #[test]
    fn empty_blocks_need_a_jump_in_every_direction() {
        for (entry, encoding, words) in samples(Fit::Scalar) {
            let start = if encoding == Encoding::Compact { 4 } else { 0 };
            let rows = words[start..start + 3 * entry.blocks()].as_chunks::<3>().0;
            let empty = rows.iter().position(|h| h[0] | h[1] == 0).unwrap();
            for direction in 0..8 {
                let mut bad = words.clone();
                bad[start + 3 * empty + 2] &= !(15 << (4 * direction));
                assert!(check(entry, encoding, &bad).is_err());
            }
        }
    }

    #[test]
    fn rejects_unsafe_offsets_and_sizes() {
        for (entry, encoding, words) in [Fit::Scalar, Fit::Directional].map(samples).concat() {
            check(entry, encoding, &words).unwrap();
            assert!(check(entry, encoding, &words[..words.len() - 1]).is_err());

            // The first block has voxels, so its third word counts the ones before it.
            let start = if encoding == Encoding::Compact { 4 } else { 0 };
            let mut bad = words.clone();
            bad[start + 2] = 0x7f00_0000;
            assert!(check(entry, encoding, &bad).is_err());

            // Damage the flags, the start of the voxels and the end of the block rows. The
            // second word is the shared colour, which can have any value.
            for word in (0..start).filter(|&word| word != 1) {
                for bit in 0..32 {
                    let mut bad = words.clone();
                    bad[word] ^= 1 << bit;
                    assert!(
                        check(entry, encoding, &bad).is_err(),
                        "word {word}, bit {bit}"
                    );
                }
            }

            // Descriptions that don't fit the data.
            let (low, high) = entry.bounds.unwrap();
            let shifted = Some((low, high - Vec3::X * entry.grid.edge));
            for wrong in [
                LevelEntry {
                    occupied: entry.occupied + 1,
                    ..entry
                },
                LevelEntry {
                    field_bytes: entry.field_bytes + 4,
                    ..entry
                },
                LevelEntry {
                    bounds: shifted,
                    ..entry
                },
                LevelEntry {
                    bounds: None,
                    ..entry
                },
            ] {
                assert!(check(wrong, encoding, &words).is_err());
            }
        }
    }
}
