//! Experimental companion to an ordinary field. Never changes .voxlets decoding.
use super::*;

const TAG: &[u8; 8] = b"VXCLUST1";

/// A 4³ block on this grid covers exactly one cluster of 2³ fine blocks.
/// There can be padding on the positive faces. Rays stop at the fine bounds.
pub fn cluster_grid(g: Grid) -> Grid {
    Grid {
        lower: g.lower,
        edge: g.edge * 2.,
        dims: ((g.dims + 7) / 8) * 4,
    }
}

/// Independent source-ray bakes and one nonnegative cost per 8³ fine cells.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterData {
    coarse: Voxels,
    errors: Vec<Vec<f32>>,
}
impl ClusterData {
    pub fn new(base: &Voxels, levels: Vec<Level>, errors: Vec<Vec<f32>>) -> Result<Self> {
        let coarse = Voxels::new(base.source_hash(), levels)?;
        let out = Self { coarse, errors };
        out.validate(base)?;
        Ok(out)
    }
    pub fn validate(&self, base: &Voxels) -> Result<()> {
        if self.coarse.source_hash() != base.source_hash()
            || self.coarse.levels.len() != base.levels.len()
            || self.errors.len() != base.levels.len()
        {
            return Err(Error::Invalid("cluster source"));
        }
        for ((f, c), e) in base
            .levels
            .iter()
            .zip(&self.coarse.levels)
            .zip(&self.errors)
        {
            if c.grid != cluster_grid(f.grid)
                || c.fit != f.fit
                || e.len() != c.grid.cells() as usize / 64
                || e.iter().any(|&x| !x.is_finite() || x < 0.)
            {
                return Err(Error::Invalid("cluster grid or errors"));
            }
        }
        Ok(())
    }
    pub fn layer(&self, k: usize) -> (&Level, &[f32]) {
        (&self.coarse.levels[k], &self.errors[k])
    }
    pub fn write(&self, mut w: impl Write) -> Result<()> {
        w.write_all(TAG)?;
        for &error in self.errors.iter().flatten() {
            w.write_all(&error.to_le_bytes())?;
        }
        self.coarse.write(w)
    }
    pub fn decode(base: &Voxels, bytes: &[u8]) -> Result<Self> {
        let mut rest = bytes
            .strip_prefix(TAG)
            .ok_or(Error::Invalid("cluster version"))?;
        let mut errors = vec![];
        for f in base.levels() {
            let n = cluster_grid(f.grid).cells() as usize / 64;
            let (data, tail) = rest
                .split_at_checked(n * 4)
                .ok_or(Error::Invalid("short cluster file"))?;
            errors.push(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect(),
            );
            rest = tail;
        }
        let out = Self {
            coarse: Voxels::decode(rest)?,
            errors,
        };
        out.validate(base)?;
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn odd_grids_and_mismatched_companions() {
        let g = Grid {
            lower: Vec3::splat(-2.4),
            dims: UVec3::new(4, 12, 16),
            edge: 0.12,
        };
        let c = cluster_grid(g);
        assert_eq!(c.dims, UVec3::new(4, 8, 8));
        assert_eq!(c.lower, g.lower);
        let empty = |grid| Level::pack(grid, Fit::Scalar, []).unwrap();
        let base = Voxels::new([0; 32], vec![empty(g)]).unwrap();
        let side = ClusterData::new(&base, vec![empty(c)], vec![vec![0.2; 4]]).unwrap();
        let mut buf = vec![];
        side.write(&mut buf).unwrap();
        assert_eq!(side, ClusterData::decode(&base, &buf).unwrap());
        for i in [0, 8, 12, buf.len() - 1] {
            assert!(ClusterData::decode(&base, &buf[..i]).is_err());
        }
        let other = Voxels::new([7; 32], vec![empty(g)]).unwrap();
        assert!(ClusterData::decode(&other, &buf).is_err());
        buf[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(ClusterData::decode(&base, &buf).is_err());
    }
}
