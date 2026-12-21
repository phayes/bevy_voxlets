//! Opt-in comparisons. Each uses the same assets, near coverage, temporal
//! sampling, draw transforms and shadow views as the production traversal.
use super::*;
use std::borrow::Cow;

/// Optional research controls. Leave this resource at Off to use the
/// traversal and clipping policies in [`VoxletSettings`].
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq)]
pub enum VoxletExperiment {
    #[default]
    Off,
    /// Compact visible 8×8 tiles on the GPU before drawing primary rays.
    Tiles,
    /// Test aligned local candidates against projected prediction error.
    Clusters { tolerance: f32 },
    /// Reuse each cluster decision until the ray crosses a region boundary.
    CachedClusters { tolerance: f32 },
    /// Precompute the selected headers once per view, instance and region.
    ClusterTable { tolerance: f32 },
    /// Rasterize each occupied voxel with an exact ray segment test.
    Splat,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) enum Layout {
    #[default]
    Regular,
    Clusters(f32),
    Cuts(f32),
    Splat,
}
impl VoxletExperiment {
    pub(crate) fn layout(self, settings: VoxletSettings) -> Layout {
        match self {
            Self::Clusters { tolerance }
            | Self::CachedClusters { tolerance }
            | Self::ClusterTable { tolerance }
                if tolerance.is_finite() && tolerance >= 0. =>
            {
                Layout::Clusters(tolerance)
            }
            Self::Off
                if [settings.traversal, settings.shadow_traversal]
                    .contains(&VoxletTraversal::Cuts) =>
            {
                let t = settings.cut_tolerance;
                Layout::Cuts(if t.is_finite() { t.max(0.) } else { 0. })
            }
            Self::Splat => Layout::Splat,
            _ => Layout::Regular,
        }
    }
}

impl VoxletAsset {
    pub(crate) fn bytes(&self, k: usize, layout: Layout) -> usize {
        let l = &self.data().levels()[k];
        l.byte_len()
            + match layout {
                Layout::Regular => 0,
                Layout::Splat => 4 * (l.occupied() + 1),
                Layout::Clusters(_) | Layout::Cuts(_) => self
                    .data()
                    .cluster(k)
                    .map_or(0, |(_, errors)| 4 * errors.len()),
            }
    }

    pub(crate) fn gpu_words(&self, k: usize, layout: Layout) -> Cow<'_, [u32]> {
        let l = &self.data().levels()[k];
        let g = l.grid();
        if layout == Layout::Regular {
            return Cow::Borrowed(l.words());
        }
        let mut data = Vec::with_capacity(self.bytes(k, layout) / 4);
        match layout {
            Layout::Regular => unreachable!(),
            Layout::Splat => {
                data.push(l.occupied() as u32);
                // One block-major cell ID per occupied record, in payload order.
                for (block, h) in l.words()[..g.cells() as usize / 64 * 3]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .enumerate()
                {
                    let mut mask = u64::from(h[0]) | (u64::from(h[1]) << 32);
                    while mask != 0 {
                        data.push(block as u32 * 64 + mask.trailing_zeros());
                        mask &= mask - 1;
                    }
                }
                data.extend(l.words());
            }
            Layout::Clusters(tolerance) | Layout::Cuts(tolerance) => {
                // Regular records stay at offset zero for other views. The
                // trailer holds one decision word per parent block. The
                // actual parent is bound from the ordinary residency cache.
                let Some((coarse, errors)) = self.data().cluster(k) else {
                    return Cow::Borrowed(l.words());
                };
                data.extend(l.words());
                for (id, (&error, h)) in errors
                    .iter()
                    .zip(coarse.words().as_chunks::<3>().0.iter())
                    .enumerate()
                {
                    let limit = if tolerance == 0. || error == f32::MAX {
                        0.
                    } else if error == 0. {
                        1.5
                    } else {
                        (0.5 * tolerance / error).min(1.5)
                    };
                    let metadata = if matches!(layout, Layout::Cuts(_)) {
                        cut_membership(limit, fine_occupied(l, id as u32), h[0] | h[1] != 0)
                    } else {
                        limit.to_bits()
                    };
                    data.push(metadata);
                }
            }
        }
        debug_assert_eq!(4 * data.len(), self.bytes(k, layout));
        Cow::Owned(data)
    }
}

// Bit i in the low byte means coarse. Bit i in the next byte means
// occupied in that cut. Band 6 always uses the original fine grid.
pub(crate) const BANDS: [f32; 6] = [0.25, 0.5, 0.75, 1., 1.25, 1.5];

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
    fn cut_masks_preserve_empty_and_missing_levels() {
        assert_eq!(cut_membership(0., true, false), 0x7f00);
        assert_eq!(cut_membership(0.74, false, true), 0x0303);
        assert_eq!(cut_membership(0.75, true, false), 0x7807);
        assert_eq!(cut_membership(1.5, true, true), 0x7f3f);
        assert_eq!(cut_membership(1.5, false, false), 0x003f);
    }
}
