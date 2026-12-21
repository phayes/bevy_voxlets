//! Shared switches for reproducible experimental comparisons.
use anyhow::{Context, Result, ensure};
use bevy_voxlets::{ClusterData, Voxels, VoxletAsset, VoxletExperiment};
use std::path::Path;

#[derive(clap::ValueEnum, Clone, Copy, Debug, Default)]
enum Method {
    #[default]
    Trace,
    Depth,
    Tiles,
    Clusters,
    Cached,
    Table,
    Splat,
}
#[derive(clap::Args, Clone, Copy, Default)]
pub struct Experiment {
    /// Compare regular traversal, depth clipping, GPU tiles, local LOD or splats.
    #[arg(long, value_enum, default_value = "trace")]
    method: Method,
    /// Maximum projected excess prediction error for clusters, cached or table.
    #[arg(long, default_value_t = 0.05)]
    cluster_error: f32,
}
impl Experiment {
    pub fn setting(&self) -> Result<VoxletExperiment> {
        ensure!(
            self.cluster_error.is_finite() && self.cluster_error >= 0.,
            "invalid cluster error"
        );
        Ok(match self.method {
            Method::Trace => VoxletExperiment::Trace,
            Method::Depth => VoxletExperiment::Depth,
            Method::Tiles => VoxletExperiment::Tiles,
            Method::Clusters => VoxletExperiment::Clusters {
                tolerance: self.cluster_error,
            },
            Method::Cached => VoxletExperiment::CachedClusters {
                tolerance: self.cluster_error,
            },
            Method::Table => VoxletExperiment::ClusterTable {
                tolerance: self.cluster_error,
            },
            Method::Splat => VoxletExperiment::Splat,
        })
    }
    pub fn asset(self, path: &Path, field: Voxels) -> Result<VoxletAsset> {
        let asset = VoxletAsset::from(field);
        if !matches!(
            self.method,
            Method::Clusters | Method::Cached | Method::Table
        ) {
            return Ok(asset);
        }
        let path = path.with_extension("clusters");
        let data = std::fs::read(&path)
            .with_context(|| format!("Bake {} with voxlets_cli --clusters", path.display()))?;
        let clusters = ClusterData::decode(asset.data(), &data)?;
        Ok(asset.with_clusters(clusters)?)
    }
}
