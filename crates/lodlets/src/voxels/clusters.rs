//! How the grids of different voxel sizes line up.
use super::*;

/// The grid for voxels twice as wide, with the same lower corner. Each of its blocks of 4×4×4
/// cells covers 2×2×2 blocks of the finer grid, so it can extend past the finer grid's upper
/// faces.
pub fn cluster_grid(g: Grid) -> Grid {
    Grid {
        lower: g.lower,
        edge: g.edge * 2.,
        dims: ((g.dims + 7) / 8) * 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_must_share_fit_and_alignment() {
        let g = Grid {
            lower: Vec3::splat(-2.4),
            dims: UVec3::new(4, 12, 16),
            edge: 0.12,
        };
        let c = cluster_grid(g);
        assert_eq!(c.dims, UVec3::new(4, 8, 8));
        assert_eq!(c.lower, g.lower);

        let empty = |grid| Level::pack(grid, Fit::Scalar, []).unwrap();
        assert!(Voxels::new([0; 16], vec![empty(g), empty(c)]).is_ok());
        let directional = Level::pack(c, Fit::Directional, []).unwrap();
        assert!(Voxels::new([1; 16], vec![empty(g), directional]).is_err());
        assert!(Voxels::new([1; 16], vec![]).is_err());
        for bad in [
            g,
            Grid {
                lower: Vec3::ZERO,
                ..c
            },
            Grid { edge: 0.35, ..c },
            Grid {
                dims: UVec3::splat(4),
                ..c
            },
        ] {
            assert!(Voxels::new([1; 16], vec![empty(g), empty(bad)]).is_err());
        }
    }
}
