//! Opt-in comparisons. Each uses the same assets, near coverage, temporal
//! sampling, draw transforms and shadow views as the production traversal.
use super::*;
use std::borrow::Cow;

/// Optional override for tile-list passes. Without this resource, dense
/// cameras can split shading and use projected masks automatically. Inserting
/// `VoxletPassExperiment::default()` forces the single-pass baseline.
/// Remove the resource to restore the production policy. This override
/// never changes the traversal method selected for a camera or light.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxletPassExperiment {
    /// Write the winning camera sample to an integer texture, then shade it.
    pub split_visibility: bool,
    /// Reject camera candidates outside projected occupied cells.
    pub camera_masks: bool,
    /// Rebuild a separate occupancy mask in each light view.
    pub shadow_masks: bool,
}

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
    #[cfg(feature = "cut-study")]
    Hierarchy,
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
                Layout::Regular | Layout::Cuts(_) => 0,
                #[cfg(feature = "cut-study")]
                Layout::Hierarchy => unreachable!("research field prepared separately"),
                Layout::Splat => 4 * (l.occupied() + 1),
                Layout::Clusters(_) => self
                    .data()
                    .cluster(k)
                    .map_or(0, |(_, errors)| 4 * errors.len()),
            }
    }

    pub(crate) fn gpu_words(&self, k: usize, layout: Layout) -> Cow<'_, [u32]> {
        let l = &self.data().levels()[k];
        let g = l.grid();
        if matches!(layout, Layout::Regular | Layout::Cuts(_)) {
            return Cow::Borrowed(l.words());
        }
        let mut data = Vec::with_capacity(self.bytes(k, layout) / 4);
        match layout {
            Layout::Regular | Layout::Cuts(_) => unreachable!(),
            #[cfg(feature = "cut-study")]
            Layout::Hierarchy => unreachable!("research field prepared separately"),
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
            Layout::Clusters(tolerance) => {
                // The per-step research controls read these limits as a trailer.
                data.extend(l.words());
                if let Some((_, errors)) = self.data().cluster(k) {
                    data.extend(
                        errors
                            .iter()
                            .map(|&e| projected_limit(tolerance, e).to_bits()),
                    );
                }
            }
        }
        debug_assert_eq!(4 * data.len(), self.bytes(k, layout));
        Cow::Owned(data)
    }
}

// A table is independent of the regular field binding. Replacing it never
// invalidates another view's mip, its dither partner or a packed scene.
pub(crate) fn cut_words(fine: &Level, parent: &Level, errors: &[f32], tolerance: f32) -> Vec<u32> {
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
pub(crate) const BANDS: [f32; 6] = [0.25, 0.5, 0.75, 1., 1.25, 1.5];

/// Coarsening an empty region into another empty region is a no-op.
/// Include fine-only and parent-only occupancy as well as occupied pairs.
pub(crate) fn active_bands(words: &[u32]) -> u32 {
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
