//! Shared sparse foliage LODs for Bevy's desktop deferred renderer.
//!
//! Add [`VoxletsPlugin`] after the normal Bevy plugins. See the `tree`
//! example for the camera's required prepasses. Assets can be supplied by
//! handle, loaded from `.voxlets` or built with the separate `voxlets_bake` crate.
#[cfg(feature = "bake")]
pub mod bake;
mod cluster_table;
mod cull;
mod experiment;
#[cfg(feature = "far-mesh")]
mod far;
pub use experiment::{VoxletExperiment, VoxletPassExperiment};
#[cfg(feature = "far-mesh")]
pub use far::ProxyHandoff;
mod near;
pub use near::{FoliageFade, FoliageMaterial};
mod prepare;
mod probe;
mod render;
use bevy::{
    asset::{AssetLoader, LoadContext, io::Reader},
    camera::visibility::VisibilitySystems,
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    mesh::MeshTag,
    prelude::*,
    render::{ExtractSchedule, Render, RenderApp, RenderSystems, camera::TemporalJitter},
    transform::TransformSystems,
};
pub use prepare::VoxletStats;
#[cfg(feature = "cut-study")]
pub use prepare::study::{CutPlan, CutPolicy, CutTrial};
pub use probe::VoxletPassProbe;
pub use render::VoxletWorkProbe;
use std::sync::Arc;
pub use voxlets_core::encoding::Encoding as VoxletEncoding;
pub use voxlets_core::{Fit, Grid, Level, Voxels};

#[derive(Asset, TypePath, Clone)]
pub struct VoxletAsset(Arc<Voxels>, Arc<voxlets_core::encoding::Profile>);
impl From<Voxels> for VoxletAsset {
    fn from(data: Voxels) -> Self {
        let profile = voxlets_core::encoding::Profile::new(&data);
        Self(Arc::new(data), Arc::new(profile))
    }
}
impl VoxletAsset {
    pub fn data(&self) -> &Voxels {
        &self.0
    }
}
#[derive(Default, TypePath)]
struct Loader;
impl AssetLoader for Loader {
    type Asset = VoxletAsset;
    type Settings = ();
    type Error = voxlets_core::Error;
    async fn load(
        &self,
        reader: &mut dyn Reader,
        _: &(),
        _: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(Voxels::decode(&bytes)?.into())
    }
    fn extensions(&self) -> &[&str] {
        &["voxlets"]
    }
}

/// A specimen placement. Share the handle freely. Set distinct seeds when
/// reproducing the same random sequence across entity lifetimes is important.
/// The renderer uses the full propagated `GlobalTransform`, including shear.
/// Parent sibling representations to a common transform to animate them together.
#[derive(Component, Clone)]
#[require(Transform, Visibility)]
pub struct Voxlet {
    pub asset: Handle<VoxletAsset>,
    pub seed: Option<u32>,
    pub cast_shadows: bool,
    /// Maximum projected cell edge in pixels. Smaller requests finer grids.
    pub pixel_error: f32,
    /// Dither between adjacent voxel levels when both are resident.
    /// Off by default so a level change costs one draw per instance.
    pub blend_levels: bool,
}
impl Voxlet {
    fn instance_seed(&self, entity: Entity) -> u32 {
        let bits = entity.to_bits();
        self.seed.unwrap_or((bits ^ (bits >> 32)) as u32)
    }
    pub fn new(asset: Handle<VoxletAsset>) -> Self {
        Self {
            asset,
            seed: None,
            cast_shadows: true,
            pixel_error: 1.5,
            blend_levels: false,
        }
    }
}

/// Override a single-camera handoff for side-by-side comparisons.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoliageMode {
    #[default]
    Auto,
    Mesh,
    Voxels,
}

/// The physical pixel measurement used for both transition midpoint and width.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffMetric {
    /// Project the finest baked cell at the centre of the asset. Independent of residency.
    #[default]
    FinestVoxel,
    /// Project the diameter of the finest grid's bounding sphere.
    Diameter,
}

/// Maximum screen-space scale in pixels per specimen unit at the grid centre.
/// Match the render world's level selection even with shear or nonuniform scaling.
fn pixel_scale(clip: Mat4, viewport: Vec2, depth: f32) -> f32 {
    (clip.row(0).truncate().length() * viewport.x).max(clip.row(1).truncate().length() * viewport.y)
        / (2. * depth.abs().max(1e-5))
}

#[derive(Clone, Copy)]
struct ProjectionSize {
    diameter: f32,
    voxel: f32,
}
impl ProjectionSize {
    fn measure(grid: Grid, clip: Mat4, viewport: Vec2) -> Self {
        let lo = grid.lower;
        let hi = grid.upper();
        let w = (clip * ((lo + hi) * 0.5).extend(1.)).w;
        if w <= 0. {
            return Self {
                diameter: f32::INFINITY,
                voxel: f32::INFINITY,
            };
        }
        Self {
            // Keep the original vertical diameter convention for explicit overrides.
            diameter: (hi - lo).length() * clip.row(1).truncate().length() * viewport.y / (2. * w),
            voxel: grid.edge * pixel_scale(clip, viewport, w),
        }
    }
}

/// Optional single-camera near handoff. Put this component on the voxlet.
/// `near` is a sibling containing the geometry represented by the asset.
/// The plugin manages its visibility. Keep shared parents and any persistent
/// geometry outside this subtree. See [`Self::for_camera`].
#[derive(Component)]
pub struct NearFoliage {
    pub camera: Entity,
    pub near: Entity,
    pub metric: HandoffMetric,
    /// Transition midpoint in the selected metric, in physical pixels.
    pub switch_pixels: f32,
    pub hysteresis: f32,
    /// Full width of the transition, centred on `switch_pixels`. Zero uses
    /// a hard switch with hysteresis. A fade requires `FoliageMaterial`.
    pub fade_pixels: f32,
    pub mode: FoliageMode,
    share: u16,
    projected: Option<ProjectionSize>,
}
impl NearFoliage {
    /// Automatic handoff at a one-pixel finest voxel, with 10% hysteresis.
    pub fn for_camera(camera: Entity, near: Entity) -> Self {
        Self {
            camera,
            near,
            metric: HandoffMetric::FinestVoxel,
            switch_pixels: 1.,
            hysteresis: 0.1,
            fade_pixels: 0.,
            mode: FoliageMode::Auto,
            share: 0,
            projected: None,
        }
    }
    /// Explicit projected diameter override, in physical pixels.
    pub fn new(camera: Entity, near: Entity, switch_pixels: f32) -> Self {
        Self {
            metric: HandoffMetric::Diameter,
            switch_pixels,
            ..Self::for_camera(camera, near)
        }
    }
    /// Set the full transition width in the same units as the midpoint.
    pub fn with_fade(mut self, pixels: f32) -> Self {
        self.fade_pixels = pixels;
        self
    }
    /// True when the near mesh participates, including during the transition.
    pub fn showing_near(&self) -> bool {
        self.share < u16::MAX
    }
    pub fn voxel_share(&self) -> f32 {
        self.share as f32 / u16::MAX as f32
    }
    /// Projected bounding sphere diameter, regardless of the selected metric.
    pub fn projected_pixels(&self) -> Option<f32> {
        self.projected.map(|s| s.diameter)
    }
    /// Projected edge of the finest baked cell, even while the mesh owns the view.
    pub fn projected_voxel_pixels(&self) -> Option<f32> {
        self.projected.map(|s| s.voxel)
    }
    fn tag(share: u16, seed: u32) -> u32 {
        ((share as u32) << 16) | ((seed ^ (seed >> 16)) << 1 & 0xfffe)
    }
    fn choose(&self, fade: bool) -> u16 {
        let Some(size) = self.projected else { return 0 };
        let px = match self.metric {
            HandoffMetric::FinestVoxel => size.voxel,
            HandoffMetric::Diameter => size.diameter,
        };
        match self.mode {
            FoliageMode::Mesh => 0,
            FoliageMode::Voxels => u16::MAX,
            FoliageMode::Auto if fade && self.fade_pixels > 0. => {
                let t = (0.5 + (self.switch_pixels - px) / self.fade_pixels).clamp(0., 1.);
                (t * t * (3. - 2. * t) * u16::MAX as f32).round() as u16
            }
            FoliageMode::Auto => {
                let margin = self.hysteresis.clamp(0., 0.95);
                let limit = self.switch_pixels
                    * if self.showing_near() {
                        1. - margin
                    } else {
                        1. + margin
                    };
                if px >= limit { 0 } else { u16::MAX }
            }
        }
    }
}

/// Scene traversal policy. All paths accept the same baked fields and
/// use the same ownership, shading, motion and first-hit contract.
/// Dense list views can separate camera visibility and shading, using
/// eight temporary bytes per target pixel up to 64 MiB per camera.
/// Eligible split views also build camera occupancy masks (32 bytes
/// per submitted instance and mip). Shadow masks require an override.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxletTraversal {
    /// Choose GPU tile lists for large overlapping views, direct draws elsewhere.
    #[default]
    Auto,
    /// One rasterized bound per instance. Depth testing picks the winner.
    PerInstance,
    /// One ray per active sample, sharing its best hit within a tile list.
    TileLists,
    /// One procedural box per instance. Unsupported views use PerInstance.
    RayQuery,
    /// Hierarchical traversal over aligned regions of uniform resolution.
    Cuts,
}

/// Sampling policy for camera rays and SGGX normals. Light views always
/// freeze the phase. Near mesh handoff uses a matching screen-space mask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxletSampling {
    /// Use temporal sampling on jittered views, instance anchoring elsewhere.
    #[default]
    Auto,
    /// Advance the stochastic sequence every frame.
    Temporal,
    /// Translate the pattern with the projected instance origin.
    Instance,
    /// Fixed screen coordinates for comparisons and capture.
    Screen,
}

/// Reuse of voxel-only depth for unchanged light views.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadowCache {
    /// Admit a layer after two consecutive identical projections and caster sets.
    #[default]
    Auto,
    /// Draw directly into Bevy's shadow attachment every frame.
    Off,
}

/// GPU level residency and traversal. Coarsest levels remain pinned for visible assets.
/// The limits are soft for pinned levels. A single oversized refinement can
/// progress on an otherwise idle frame. Zero upload bytes pauses refinement.
#[derive(Resource, Clone, Copy)]
pub struct VoxletSettings {
    /// Camera traversal. Can change between frames without a new bake.
    pub traversal: VoxletTraversal,
    /// Independent traversal policy for light views.
    pub shadow_traversal: VoxletTraversal,
    /// Sampling policy for camera views.
    pub sampling: VoxletSampling,
    /// Additional shadow mip bias in octaves. Positive selects coarser
    /// shadow levels without changing the camera or mesh transition.
    pub shadow_lod_bias: f32,
    /// Cache static light layers independently of traversal.
    pub shadow_cache: ShadowCache,
    /// Shorten primary rays to this frame's opaque prepass depth.
    pub opaque_depth_clipping: bool,
    /// Maximum projected error for coarse substitutions with Cuts.
    /// Zero keeps the original grid in every occupied region.
    pub cut_tolerance: f32,
    /// Immutable fields are encoded at admission. Changing this invalidates GPU levels only.
    pub encoding: VoxletEncoding,
    /// Use grouped masks on mips where they save directory space.
    pub sparse_directory: bool,
    pub upload_bytes_per_frame: usize,
    pub resident_bytes: usize,
    /// Set false for fixed screen-space debug captures, overriding `sampling`.
    pub temporal_sampling: bool,
}
impl Default for VoxletSettings {
    fn default() -> Self {
        Self {
            traversal: VoxletTraversal::Auto,
            shadow_traversal: VoxletTraversal::Auto,
            sampling: VoxletSampling::Auto,
            shadow_lod_bias: 0.,
            shadow_cache: ShadowCache::Auto,
            opaque_depth_clipping: true,
            cut_tolerance: 0.,
            encoding: VoxletEncoding::Original,
            sparse_directory: false,
            upload_bytes_per_frame: 4 << 20,
            resident_bytes: 128 << 20,
            temporal_sampling: true,
        }
    }
}

impl VoxletSettings {
    fn for_view(self, shadow: bool) -> VoxletTraversal {
        if shadow {
            self.shadow_traversal
        } else {
            self.traversal
        }
    }
    fn sampling_for(self, jitter: bool) -> VoxletSampling {
        if !self.temporal_sampling {
            return VoxletSampling::Screen;
        }
        match self.sampling {
            VoxletSampling::Auto if jitter => VoxletSampling::Temporal,
            VoxletSampling::Auto => VoxletSampling::Instance,
            other => other,
        }
    }
    fn lod_scale(self, shadow: bool) -> f32 {
        if shadow && self.shadow_lod_bias.is_finite() {
            (-self.shadow_lod_bias.clamp(-32., 32.)).exp2()
        } else {
            1.
        }
    }
}

pub struct VoxletsPlugin;
impl Plugin for VoxletsPlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<VoxletAsset>()
            .init_asset_loader::<Loader>()
            .init_resource::<VoxletSettings>()
            .init_resource::<VoxletExperiment>()
            .add_systems(
                PostUpdate,
                handoff
                    .after(TransformSystems::Propagate)
                    .before(VisibilitySystems::VisibilityPropagate),
            );
        if app.get_sub_app(RenderApp).is_none() {
            return;
        }
        near::install(app);
        let render = app.sub_app_mut(RenderApp);
        render
            .init_resource::<prepare::Scene>()
            .init_resource::<prepare::Cache>()
            .init_resource::<VoxletStats>()
            .add_systems(ExtractSchedule, prepare::extract)
            .add_systems(
                Render,
                prepare::prepare.in_set(RenderSystems::PrepareResources),
            );
        render::install(render);
    }
}

type HandoffCameras<'w, 's> = Query<
    'w,
    's,
    (
        &'static Camera,
        &'static GlobalTransform,
        &'static Msaa,
        Has<TemporalJitter>,
    ),
    (
        With<Camera3d>,
        With<DeferredPrepass>,
        With<DepthPrepass>,
        With<NormalPrepass>,
        With<MotionVectorPrepass>,
    ),
>;

#[derive(bevy::ecs::system::SystemParam)]
struct NearMeshes<'w, 's> {
    children: Query<'w, 's, &'static Children>,
    meshes: FadingMeshes<'w, 's>,
    commands: Commands<'w, 's>,
}

type FadingMeshes<'w, 's> = Query<
    'w,
    's,
    (
        Has<MeshMaterial3d<FoliageMaterial>>,
        Option<&'static mut MeshTag>,
    ),
    With<Mesh3d>,
>;

fn handoff(
    mut pairs: Query<(Entity, &Voxlet, &GlobalTransform, &mut NearFoliage)>,
    NearMeshes {
        children,
        mut meshes,
        mut commands,
    }: NearMeshes,
    settings: Res<VoxletSettings>,
    cameras: HandoffCameras,
    assets: Res<Assets<VoxletAsset>>,
    mut visibility: Query<&mut Visibility>,
) {
    for (entity, vox, gt, mut pair) in &mut pairs {
        let Ok(mut near) = visibility.get_mut(pair.near) else {
            pair.share = u16::MAX;
            pair.projected = None;
            continue;
        };
        let projected = (|| {
            let (camera, cam, msaa, _) = cameras.get(pair.camera).ok()?;
            if !camera.is_active || *msaa != Msaa::Off {
                return None;
            }
            let size = camera.physical_viewport_size()?;
            let grid = assets.get(&vox.asset)?.data().levels()[0].grid();
            let clip = camera.clip_from_view() * cam.to_matrix().inverse() * gt.to_matrix();
            Some(ProjectionSize::measure(grid, clip, size.as_vec2()))
        })();
        pair.projected = projected;
        let mut share = pair.choose(true);
        let partial = |value| value != 0 && value != u16::MAX;
        // A subtree must relinquish depth as a unit. Keep the existing hard
        // switch if even one ordinary mesh lacks the complementary material.
        if partial(share) || partial(pair.share) {
            let members = || std::iter::once(pair.near).chain(children.iter_descendants(pair.near));
            if members().any(|id| matches!(meshes.get(id), Ok((false, _)))) {
                share = pair.choose(false);
            }
            let tag = if partial(share) {
                NearFoliage::tag(share, vox.instance_seed(entity))
                    | u32::from(cameras.get(pair.camera).is_ok_and(|(_, _, _, jitter)| {
                        settings.sampling_for(jitter) == VoxletSampling::Temporal
                    }))
            } else {
                0
            };
            for id in members() {
                if let Ok((true, slot)) = meshes.get_mut(id) {
                    match slot {
                        Some(mut old) => {
                            if old.value != tag {
                                old.value = tag;
                            }
                        }
                        None => {
                            commands
                                .entity(id)
                                .insert(MeshTag::with_type::<FoliageFade>(tag));
                        }
                    }
                }
            }
        }
        pair.share = share;
        let next = if pair.showing_near() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *near != next {
            *near = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_sampling_is_view_local_and_shadow_bias_is_independent() {
        let mut s = VoxletSettings::default();
        assert_eq!(s.sampling_for(false), VoxletSampling::Instance);
        assert_eq!(s.sampling_for(true), VoxletSampling::Temporal);
        s.sampling = VoxletSampling::Temporal;
        assert_eq!(s.sampling_for(false), VoxletSampling::Temporal);
        s.temporal_sampling = false;
        assert_eq!(s.sampling_for(true), VoxletSampling::Screen);
        assert_eq!(s.lod_scale(true), 1.);
        s.shadow_lod_bias = 1.;
        assert_eq!(s.lod_scale(false), 1.);
        assert_eq!(s.lod_scale(true), 0.5);
        s.shadow_lod_bias = f32::NAN;
        assert_eq!(s.lod_scale(true), 1.);
    }
    #[test]
    fn automatic_handoff_uses_the_finest_cell() {
        let mut p = NearFoliage::for_camera(Entity::PLACEHOLDER, Entity::PLACEHOLDER);
        let grid = Grid {
            lower: Vec3::splat(-0.5),
            edge: 0.25,
            dims: UVec3::splat(4),
        };
        let project = |scale: f32| {
            ProjectionSize::measure(grid, Mat4::from_scale(Vec3::splat(scale)), Vec2::splat(8.))
        };
        for (scale, near) in [(1., true), (0.89, false), (1.08, false), (1.11, true)] {
            p.projected = Some(project(scale));
            p.share = p.choose(true);
            assert_eq!(p.showing_near(), near);
        }
        p = p.with_fade(0.5);
        for (scale, share) in [(1.25, 0), (1., 32768), (0.75, 65535)] {
            p.projected = Some(project(scale));
            assert_eq!(p.choose(true), share);
        }
        assert_eq!(p.projected_voxel_pixels(), Some(0.75));
        assert!(p.projected_pixels().unwrap() > 5.);
        p.projected = None;
        assert_eq!(p.choose(true), 0);
    }

    #[test]
    fn physical_voxel_size_tracks_projection_scale_and_resolution() {
        let g = Grid {
            lower: Vec3::splat(-0.5),
            edge: 0.25,
            dims: UVec3::splat(4),
        };
        let view = Mat4::from_translation(-Vec3::Z * 100.);
        use bevy::camera::CameraProjection;
        let perspective = |fov| {
            PerspectiveProjection {
                fov,
                aspect_ratio: 2.,
                ..default()
            }
            .get_clip_from_view()
        };
        let projection = perspective(std::f32::consts::FRAC_PI_2);
        let size = Vec2::new(1600., 800.);
        let base = projection * view;
        let px = |clip, viewport| ProjectionSize::measure(g, clip, viewport).voxel;
        assert!((px(base, size) - 1.).abs() < 1e-5);
        assert!((px(base, size * 2.) - 2.).abs() < 1e-5);
        let mut affine = Mat4::from_scale(Vec3::new(-2., 1., 1.));
        affine.y_axis.x = 1.;
        assert!((px(base * affine, size) - 5f32.sqrt()).abs() < 1e-5);
        let zoom = perspective(0.7);
        assert!(px(zoom * view, size) > 2.);
        assert!(px(projection * view.inverse(), size).is_infinite());
    }

    #[test]
    fn fade_has_exact_endpoints_and_reverses() {
        let mut p =
            NearFoliage::new(Entity::PLACEHOLDER, Entity::PLACEHOLDER, 240.).with_fade(120.);
        for (pixels, want) in [
            (300., 0),
            (240., 32768),
            (180., 65535),
            (140., 65535),
            (240., 32768),
            (400., 0),
        ] {
            p.projected = Some(ProjectionSize {
                diameter: pixels,
                voxel: 0.,
            });
            p.share = p.choose(true);
            assert_eq!(p.share, want);
        }
        p.mode = FoliageMode::Voxels;
        assert_eq!(p.choose(true), 65535);
        p.projected = None;
        assert_eq!(p.choose(true), 0);
    }
    #[test]
    fn ordinary_mesh_keeps_hysteresis() {
        let mut p = NearFoliage::new(Entity::PLACEHOLDER, Entity::PLACEHOLDER, 200.).with_fade(80.);
        for (pixels, want) in [(185., 0), (179., 65535), (215., 65535), (221., 0)] {
            p.projected = Some(ProjectionSize {
                diameter: pixels,
                voxel: 0.,
            });
            p.share = p.choose(false);
            assert_eq!(p.share, want);
        }
    }
}
