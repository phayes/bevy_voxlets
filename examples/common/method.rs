//! Shared controls for production traversal and research comparisons.
mod packing;
use anyhow::{Result, ensure};
use bevy::prelude::App;
use bevy_voxlets::{VoxletExperiment, VoxletSettings, VoxletStats, VoxletTraversal};

#[derive(clap::ValueEnum, Clone, Copy, Debug, Default)]
enum Method {
    #[default]
    Auto,
    Instance,
    Trace,
    Depth,
    Query,
    Lists,
    Cuts,
    Tiles,
    Clusters,
    Cached,
    Table,
    Splat,
}

#[derive(clap::Args, Clone, Copy, Default)]
pub struct Experiment {
    #[command(flatten)]
    packing: packing::Packing,
    /// Traversal policy or a research control. Trace disables clipping.
    #[arg(long, value_enum, default_value = "auto")]
    method: Method,
    /// Also select this traversal policy for the shadow views.
    #[arg(long)]
    scene_shadows: bool,
    /// Disable opaque prepass clipping independently of camera traversal.
    #[arg(long)]
    no_depth_clip: bool,
    /// Coarse error tolerance. Cuts default to zero, cluster controls to 0.05.
    #[arg(long)]
    cluster_error: Option<f32>,
}

impl Experiment {
    /// Do not label a clipped fallback as a successful indexed replay.
    pub fn verify(&self, s: VoxletStats) -> Result<()> {
        if matches!(self.method, Method::Query | Method::Lists) {
            ensure!(
                s.indexed_views > 0
                    && s.index_fallback_views == 0
                    && (!matches!(self.method, Method::Query) || s.query_instances > 0),
                "scene traversal fell back to per-instance draws, check device features and scene size"
            );
        }
        if matches!(self.method, Method::Cuts) {
            ensure!(s.cut_bands.iter().sum::<usize>() > 0, "no cut selected");
            ensure!(
                s.deferred_cut_tables == 0 && s.missing_cut_parents == 0,
                "cut traversal fell back to the ordinary mip"
            );
        }
        Ok(())
    }
    pub fn install(&self, app: &mut App) -> Result<()> {
        let tolerance = self.cluster_error.unwrap_or(0.05);
        ensure!(
            tolerance.is_finite() && tolerance >= 0.,
            "invalid cluster error"
        );
        let (method, control) = match self.method {
            Method::Auto => (VoxletTraversal::Auto, VoxletExperiment::Off),
            Method::Instance | Method::Trace | Method::Depth => {
                (VoxletTraversal::PerInstance, VoxletExperiment::Off)
            }
            Method::Query => (VoxletTraversal::RayQuery, VoxletExperiment::Off),
            Method::Lists => (VoxletTraversal::TileLists, VoxletExperiment::Off),
            Method::Cuts => (VoxletTraversal::Cuts, VoxletExperiment::Off),
            Method::Tiles => (VoxletTraversal::Auto, VoxletExperiment::Tiles),
            Method::Clusters => (
                VoxletTraversal::Auto,
                VoxletExperiment::Clusters { tolerance },
            ),
            Method::Cached => (
                VoxletTraversal::Auto,
                VoxletExperiment::CachedClusters { tolerance },
            ),
            Method::Table => (
                VoxletTraversal::Auto,
                VoxletExperiment::ClusterTable { tolerance },
            ),
            Method::Splat => (VoxletTraversal::Auto, VoxletExperiment::Splat),
        };
        ensure!(
            control == VoxletExperiment::Off || (!self.scene_shadows && !self.no_depth_clip),
            "experimental controls use fixed shadow and clipping settings"
        );
        app.insert_resource(control);
        let mut settings = app.world_mut().resource_mut::<VoxletSettings>();
        self.packing.set(&mut settings);
        settings.traversal = method;
        settings.shadow_traversal = if self.scene_shadows {
            method
        } else {
            VoxletTraversal::Auto
        };
        settings.opaque_depth_clipping =
            !self.no_depth_clip && !matches!(self.method, Method::Trace);
        settings.cut_tolerance = self.cluster_error.unwrap_or(0.);
        Ok(())
    }
}
