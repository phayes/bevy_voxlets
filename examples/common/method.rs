//! Shared controls for production traversal and research comparisons.
mod packing;
use anyhow::{Result, ensure};
use bevy::prelude::App;
use bevy_voxlets::{
    ShadowCache, VoxletExperiment, VoxletPassExperiment, VoxletSampling, VoxletSettings,
    VoxletStats, VoxletTraversal,
};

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

#[derive(clap::ValueEnum, Clone, Copy, Default)]
enum Sampling {
    #[default]
    Auto,
    Temporal,
    Instance,
    Screen,
}

#[derive(clap::ValueEnum, Clone, Copy)]
enum MaskViews {
    Camera,
    Shadows,
    Both,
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
    /// Disable automatic splitting and occupancy masks for baseline measurements.
    #[arg(long, conflicts_with_all = ["split_visibility", "projected_masks"])]
    baseline_passes: bool,
    /// Separate camera traversal from material evaluation (--method lists).
    #[arg(long)]
    split_visibility: bool,
    /// Reject empty regions before tracing (--method lists, add --scene-shadows for lights).
    #[arg(long, value_enum)]
    projected_masks: Option<MaskViews>,
    /// Disable opaque prepass clipping independently of camera traversal.
    #[arg(long)]
    no_depth_clip: bool,
    /// Optical and normal samples. Auto advances the pattern on jittered cameras.
    #[arg(long, value_enum, default_value = "auto")]
    sampling: Sampling,
    /// Additional mip bias for light views, in octaves.
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    shadow_lod_bias: f32,
    /// Rebuild all shadow views for comparisons.
    #[arg(long)]
    no_shadow_cache: bool,
    /// Coarse error tolerance. Cuts default to zero, cluster controls to 0.05.
    #[arg(long)]
    cluster_error: Option<f32>,
}

impl Experiment {
    fn passes(self) -> VoxletPassExperiment {
        VoxletPassExperiment {
            split_visibility: self.split_visibility,
            camera_masks: matches!(
                self.projected_masks,
                Some(MaskViews::Camera | MaskViews::Both)
            ),
            shadow_masks: matches!(
                self.projected_masks,
                Some(MaskViews::Shadows | MaskViews::Both)
            ),
        }
    }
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
        let passes = self.passes();
        ensure!(
            s.pass_fallback_views == 0
                && (!self.baseline_passes
                    || (s.visibility_bytes == 0
                        && s.camera_mask_bytes == 0
                        && s.shadow_mask_bytes == 0))
                && (!passes.split_visibility || s.visibility_bytes > 0)
                && (!passes.camera_masks || s.camera_mask_bytes > 0)
                && (!passes.shadow_masks || s.shadow_mask_bytes > 0 || s.cached_shadow_views > 0),
            "requested pass was unavailable or had no applicable view: {passes:?}, {s:?}"
        );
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
        let passes = self.passes();
        ensure!(
            passes == VoxletPassExperiment::default()
                || matches!(method, VoxletTraversal::TileLists),
            "--split-visibility and --projected-masks require --method lists"
        );
        ensure!(
            !passes.shadow_masks || self.scene_shadows,
            "projected shadow masks require --scene-shadows"
        );
        app.insert_resource(control);
        if self.baseline_passes || passes != VoxletPassExperiment::default() {
            app.insert_resource(passes);
        } else {
            app.world_mut().remove_resource::<VoxletPassExperiment>();
        }
        let mut settings = app.world_mut().resource_mut::<VoxletSettings>();
        self.packing.set(&mut settings);
        ensure!(self.shadow_lod_bias.is_finite(), "invalid shadow LOD bias");
        settings.sampling = match self.sampling {
            Sampling::Auto => VoxletSampling::Auto,
            Sampling::Temporal => VoxletSampling::Temporal,
            Sampling::Instance => VoxletSampling::Instance,
            Sampling::Screen => VoxletSampling::Screen,
        };
        settings.shadow_lod_bias = self.shadow_lod_bias;
        settings.shadow_cache = if self.no_shadow_cache {
            ShadowCache::Off
        } else {
            ShadowCache::Auto
        };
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
