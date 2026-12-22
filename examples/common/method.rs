//! Shared controls for production traversal and research comparisons.
mod packing;
use anyhow::{Result, ensure};
use bevy::prelude::App;
use bevy_voxlets::{
    ShadowCache, VoxletPassExperiment, VoxletSampling, VoxletSettings, VoxletStats, VoxletTraversal,
};

#[derive(clap::ValueEnum, Clone, Copy, Debug, Default)]
enum Method {
    #[default]
    Auto,
    Instance,
    Query,
    Lists,
    Cuts,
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
    /// Traversal policy, independent of opaque depth clipping.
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
    /// Projected error tolerance for --method cuts. Zero preserves the selected mip.
    #[arg(long, alias = "cluster-error", default_value_t = 0.)]
    cut_tolerance: f32,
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
        ensure!(
            self.cut_tolerance.is_finite() && self.cut_tolerance >= 0.,
            "invalid cut tolerance"
        );
        let method = match self.method {
            Method::Auto => VoxletTraversal::Auto,
            Method::Instance => VoxletTraversal::PerInstance,
            Method::Query => VoxletTraversal::RayQuery,
            Method::Lists => VoxletTraversal::TileLists,
            Method::Cuts => VoxletTraversal::Cuts,
        };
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
        settings.opaque_depth_clipping = !self.no_depth_clip;
        settings.cut_tolerance = self.cut_tolerance;
        Ok(())
    }
}
