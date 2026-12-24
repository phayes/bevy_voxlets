//! Aligned coarse candidates are part of the standard asset.
use super::*;

/// A 4³ block on this grid covers exactly one cluster of 2³ fine blocks.
/// There can be padding on the positive faces. Rays stop at the fine bounds.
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
    fn aligned_round_trip_rejects_malformed_and_truncated_data() {
        let g = Grid {
            lower: Vec3::splat(-2.4),
            dims: UVec3::new(4, 12, 16),
            edge: 0.12,
        };
        let c = cluster_grid(g);
        assert_eq!(c.dims, UVec3::new(4, 8, 8));
        assert_eq!(c.lower, g.lower);
        let empty = |grid| Level::pack(grid, Fit::Scalar, []).unwrap();
        let asset =
            Voxels::from_calibrated([0; 16], vec![empty(g), empty(c)], vec![vec![0.2; 4]]).unwrap();
        let mut buf = vec![];
        asset.write(&mut buf).unwrap();
        assert_eq!(asset, Voxels::decode(&buf).unwrap());
        for i in 0..buf.len() {
            assert!(Voxels::decode(&buf[..i]).is_err());
        }
        for bad in [f32::NAN, f32::INFINITY, -1.] {
            let errors = vec![vec![0.2, 0.2, 0.2, bad]];
            assert!(Voxels::from_calibrated([0; 16], vec![empty(g), empty(c)], errors).is_err());
        }
        assert!(
            Voxels::from_calibrated([0; 16], vec![empty(g), empty(g)], vec![vec![0.2; 4]]).is_err()
        );
        assert!(Voxels::from_calibrated([0; 16], vec![empty(g), empty(c)], vec![]).is_err());
        for bad in [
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
            assert!(Voxels::exact([1; 16], vec![empty(g), empty(bad)]).is_err());
        }
        let exact = Voxels::exact([9; 16], vec![empty(g), empty(c)]).unwrap();
        assert!(exact.cluster(1).is_none());
        assert!(std::ptr::eq(
            exact.cluster(0).unwrap().0,
            &exact.levels()[1]
        ));

        assert!(exact.cluster(0).unwrap().1.iter().all(|&x| x == f32::MAX));
    }
}
