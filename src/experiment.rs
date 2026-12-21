//! Opt-in comparisons. Each uses the same assets, near coverage, temporal
//! sampling, draw transforms and shadow views as the production traversal.
use super::*;
use std::borrow::Cow;

/// Set this resource before rendering. Switching field layouts at runtime
/// invalidates existing uploads. The default needs no companion file.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq)]
pub enum VoxletExperiment {
    #[default]
    Trace,
    /// Clip each primary ray to this frame's prepass depth.
    Depth,
    /// Compact visible 8×8 tiles on the GPU before drawing primary rays.
    Tiles,
    /// Test aligned local candidates against projected prediction error.
    /// Uncalibrated assets fall back to Trace.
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
    Splat,
}
impl VoxletExperiment {
    pub(crate) fn layout(self, asset: &VoxletAsset) -> Layout {
        match self {
            Self::Clusters { tolerance }
            | Self::CachedClusters { tolerance }
            | Self::ClusterTable { tolerance }
                if asset.1.is_some() && tolerance.is_finite() && tolerance >= 0. =>
            {
                Layout::Clusters(tolerance)
            }
            Self::Splat => Layout::Splat,
            _ => Layout::Regular,
        }
    }
}

impl VoxletAsset {
    /// Validate the source key, grid alignment and all records before use.
    pub fn with_clusters(mut self, data: ClusterData) -> Result<Self, voxlets_core::Error> {
        data.validate(self.data())?;
        self.1 = Some(Arc::new(data));
        Ok(self)
    }

    pub(crate) fn bytes(&self, k: usize, layout: Layout) -> usize {
        let l = &self.data().levels()[k];
        l.byte_len()
            + match layout {
                Layout::Regular => 0,
                Layout::Splat => 4 * (l.occupied() + 1),
                Layout::Clusters(_) => {
                    let (coarse, errors) = self.1.as_ref().unwrap().layer(k);
                    coarse.byte_len() + 4 * errors.len()
                }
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
            Layout::Clusters(tolerance) => {
                // Prefix each coarse header with the largest projected fine
                // edge allowed for the whole region. Fine records follow the
                // headers, then coarse records. Offsets are in records.
                let (coarse, errors) = self.1.as_ref().unwrap().layer(k);
                for (&error, h) in errors.iter().zip(coarse.words().as_chunks::<3>().0.iter()) {
                    let limit = if tolerance == 0. || error == f32::MAX {
                        0.
                    } else if error == 0. {
                        1.5
                    } else {
                        (0.5 * tolerance / error).min(1.5)
                    };
                    data.extend([limit.to_bits(), h[0], h[1], h[2] + l.occupied() as u32]);
                }
                data.extend(l.words());
                data.extend(&coarse.words()[3 * errors.len()..]);
            }
        }
        debug_assert_eq!(4 * data.len(), self.bytes(k, layout));
        Cow::Owned(data)
    }
}
