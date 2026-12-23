//! Per-region decisions for two adjacent, aligned voxel levels.
use super::{Level, UVec3};

// A table is independent of the regular field binding. Replacing it never
// invalidates another view's mip, its dither partner or a packed scene.
pub(super) fn cut_words(fine: &Level, parent: &Level, errors: &[f32], tolerance: f32) -> Vec<u32> {
    errors
        .iter()
        .enumerate()
        .map(|(i, &e)| {
            let h = &parent.words()[3 * i..];
            cut_membership(
                projected_limit(tolerance, e),
                fine_occupied(fine, i as u32),
                h[0] | h[1] != 0,
            )
        })
        .collect()
}

/// Use the tolerance, streamed errors and occupancy to choose detail per region.
pub(super) fn streamed_words(cuts: &voxlets_core::stream::Cuts, tolerance: f32) -> Vec<u32> {
    cuts.errors
        .iter()
        .enumerate()
        .map(|(i, &e)| {
            let (fine, parent) = cuts.occupied(i);
            cut_membership(projected_limit(tolerance, e), fine, parent)
        })
        .collect()
}

fn projected_limit(tolerance: f32, error: f32) -> f32 {
    if tolerance == 0. || error == f32::MAX {
        0.
    } else if error == 0. {
        1.5
    } else {
        (0.5 * tolerance / error).min(1.5)
    }
}

// Bit i in the low byte means coarse. Bit i in the next byte means
// occupied in that cut. Band 6 always uses the original fine grid.
pub(super) const BANDS: [f32; 6] = [0.25, 0.5, 0.75, 1., 1.25, 1.5];

/// Coarsening an empty region into another empty region is a no-op.
/// Include fine-only and parent-only occupancy as well as occupied pairs.
pub(super) fn active_bands(words: &[u32]) -> u32 {
    words
        .iter()
        .filter(|&&w| w >> 8 != 0)
        .fold(0, |mask, &w| mask | (w & 0x3f))
}

fn cut_membership(limit: f32, fine: bool, coarse: bool) -> u32 {
    let mask = (1u32 << BANDS.partition_point(|&cap| cap <= limit)) - 1;
    let occupied = (if fine { 0x7f ^ mask } else { 0 }) | (if coarse { mask } else { 0 });
    mask | (occupied << 8)
}

fn fine_occupied(level: &Level, id: u32) -> bool {
    let dims = level.grid().dims / 4;
    let regions = (dims + 1) / 2;
    let start = 2 * UVec3::new(
        id % regions.x,
        id / regions.x % regions.y,
        id / (regions.x * regions.y),
    );
    (0..8).any(|b| {
        let p = start + UVec3::new(b & 1, (b >> 1) & 1, b >> 2);
        if p.cmpge(dims).any() {
            return false;
        }
        let i = 3 * (p.x + dims.x * (p.y + dims.y * p.z)) as usize;
        level.words()[i] | level.words()[i + 1] != 0
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streamed_scores_rebuild_the_same_table() {
        use voxlets_core::{Fit, Grid, Voxels, cluster_grid, stream};
        let fine = Grid {
            lower: bevy::math::Vec3::ZERO,
            edge: 0.25,
            // An odd number of blocks leaves the final parent region only partly
            // covered.
            dims: UVec3::new(20, 12, 8),
        };
        let cell = [0xff00, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0];
        let coarse = cluster_grid(fine);
        let field =
            |g, cells: &[u32]| Level::pack(g, Fit::Scalar, cells.iter().map(|&i| (i, cell)));
        let regions = coarse.cells() / 64;
        let errors: Vec<_> = (0..regions)
            .map(|i| [0., 0.01, 0.2, f32::MAX][i as usize % 4])
            .collect();
        let data = Voxels::from_calibrated(
            [5; 16],
            vec![
                field(fine, &[0, 64 * 4, 64 * 17 + 3, fine.cells() - 1]).unwrap(),
                field(coarse, &[1, 64, 64 * 3 + 9]).unwrap(),
            ],
            vec![errors],
        )
        .unwrap();
        let mut file = vec![];
        stream::write(&data, Default::default(), |_| Ok(None), &mut file).unwrap();
        let mut archive = stream::Archive::open(std::io::Cursor::new(file), 1 << 20).unwrap();
        let cuts = archive
            .read_cuts(0, |_, _| unreachable!())
            .unwrap()
            .unwrap();
        let (parent, errors) = data.cluster(0).unwrap();
        for tolerance in [0., 0.001, 0.02, 0.5, 100.] {
            let expected = cut_words(&data.levels()[0], parent, errors, tolerance);
            assert_eq!(streamed_words(&cuts, tolerance), expected);
        }
    }

    #[test]
    fn cut_masks_preserve_empty_and_missing_levels() {
        assert_eq!(cut_membership(0., true, false), 0x7f00);
        assert_eq!(cut_membership(0.74, false, true), 0x0303);
        assert_eq!(cut_membership(0.75, true, false), 0x7807);
        assert_eq!(cut_membership(1.5, true, true), 0x7f3f);
        assert_eq!(cut_membership(1.5, false, false), 0x003f);
        assert_eq!(active_bands(&[0x003f, 0x7f00]), 0);
        assert_eq!(active_bands(&[0x003f, 0x0303, 0x7807]), 7);
        assert_eq!(active_bands(&[0x3f3f]), 0x3f);
    }
}
