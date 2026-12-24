//! Draw triangles near the camera and voxels farther away with Bevy's desktop deferred renderer.
//!
//! A [`VoxletAsset`] stores how much light a mesh blocks, its colours and the directions
//! its surfaces face. Copies share the baked voxels and can have their own transforms
//! and sampling patterns.
//!
//! Add [`VoxletsPlugin`] after Bevy's default plugins. Use a deferred camera with depth,
//! normal, motion vector and deferred prepasses. Disable MSAA. Voxels can cast shadows
//! in directional light cascades.
//!
//! Pair a near mesh with its baked voxels using [`VoxletHandoff`]. The `handoff` example
//! creates an opaque rock and a leaf with transparent cutouts without external assets.
//!
//! ```
//! use bevy::prelude::*;
//! use bevy_voxlets::{Voxlet, VoxletAsset, VoxletFadeMaterial, VoxletHandoff};
//!
//! fn materials(assets: &mut Assets<VoxletFadeMaterial>, leaves: Handle<Image>) {
//!     let rock = assets.add(VoxletFadeMaterial::default());
//!     let sprig = assets.add(VoxletFadeMaterial {
//!         base: StandardMaterial {
//!             base_color_texture: Some(leaves),
//!             alpha_mode: AlphaMode::Mask(0.75),
//!             double_sided: true,
//!             cull_mode: None,
//!             ..default()
//!         },
//!         ..default()
//!     });
//! }
//!
//! fn pair(commands: &mut Commands, camera: Entity, parent: Entity,
//!         near: Entity, baked: Handle<VoxletAsset>) {
//!     // The near mesh is another child of the same parent.
//!     commands.spawn((
//!         Voxlet::new(baked),
//!         VoxletHandoff::for_camera(camera, near).with_fade(0.5),
//!         ChildOf(parent),
//!     ));
//! }
//! ```
//!
//! Use [`VoxletFadeMaterial`] to fade between the mesh and its voxels. Ordinary materials
//! switch abruptly, with a margin to prevent flicker near the switch distance.
//! Enable `bake` to convert Bevy meshes and images, and `gpu-bake` to bake on the GPU.
//!
//! Enable `models` to draw a combined model from a `.voxmodel` file or GPU buffers.
//! Tags decide which parts of a `VoxletModel` change from triangles to voxels.
//! A `VoxletFarGroup` can draw the voxels of many distant models as one mesh.
#[cfg(feature = "bake")]
pub mod bake;
#[cfg(feature = "far-mesh")]
mod far;
#[cfg(feature = "far-mesh")]
pub use far::ProxyHandoff;
#[cfg(feature = "models")]
mod meshlets;
#[cfg(feature = "models")]
#[doc(hidden)]
pub use meshlets::MatteMeshlets;
#[cfg(feature = "models")]
pub use meshlets::{
    FadingMaterialPlugin, FarQuality, LodQuality, ShowRepresentations, SkipHiddenMeshlets,
    ViewQuality, VoxletFarGroup, VoxletFarMember, VoxletModel, VoxletModelAsset,
    VoxletModelMaterials, VoxletModelSettings, VoxletModelStats,
};
/// Tools to bake, save and load combined models for [`VoxletModel`].
#[cfg(feature = "models")]
pub use voxlets_model as models;
mod near;
mod ownership;
pub use near::{VoxletFade, VoxletFadeMaterial};
mod prepare;
mod probe;
mod render;
mod stream;
use bevy::{
    asset::{AssetLoader, LoadContext, io::Reader},
    camera::visibility::VisibilitySystems,
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    mesh::MeshTag,
    prelude::*,
    render::{ExtractSchedule, Render, RenderApp, RenderSystems, camera::TemporalJitter},
    transform::TransformSystems,
};
#[cfg(feature = "cut-study")]
pub use prepare::study::{CutPlan, CutPolicy, CutTrial};
pub use prepare::{GatheredFields, ResidentField, VoxletFields, VoxletStats, VoxletStreamStats};
pub use probe::{VoxletPassExperiment, VoxletPassProbe};
pub use render::VoxletWorkProbe;
use std::sync::Arc;
pub use stream::{FileRanges, HEAD_LIMIT, MemoryRanges, RangeFuture, RangeSource, VoxletStreaming};
pub use voxlets_core::encoding::Encoding as VoxletEncoding;
pub use voxlets_core::{Fit, Grid, Level, Voxels};

/// Shareable voxel levels loaded from a `.voxlets` file or created from [`Voxels`].
#[derive(Asset, TypePath, Clone)]
pub struct VoxletAsset(Arc<stream::Backing>);
impl From<Voxels> for VoxletAsset {
    fn from(data: Voxels) -> Self {
        let profile = voxlets_core::encoding::Profile::new(&data);
        Self(Arc::new(stream::Backing::Memory { data, profile }))
    }
}
impl VoxletAsset {
    /// Borrow all levels of a fully decoded asset.
    ///
    /// # Panics
    ///
    /// Panics for streamed assets. If the source might be a `.voxstream` file, use
    /// [`Self::decoded`] to check availability or [`Self::grid`] for grid dimensions.
    pub fn data(&self) -> &Voxels {
        self.decoded()
            .expect("a streamed asset has no decoded levels")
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

/// A placement of a baked object. Share the handle freely. Set distinct seeds when
/// reproducing the same random sequence across entity lifetimes is important.
/// The renderer uses the full propagated `GlobalTransform`, including shear.
/// Parent sibling representations to a common transform to animate them together.
#[derive(Component, Clone)]
#[require(Transform, Visibility)]
pub struct Voxlet {
    /// Baked levels, shared by all instances with this handle.
    pub asset: Handle<VoxletAsset>,
    /// Independent sample sequence. Defaults to a value derived from the entity.
    pub seed: Option<u32>,
    /// Cast into directional shadow cascades. Enabled by default.
    pub cast_shadows: bool,
    /// Target projected cell edge in pixels (default 1.5). Smaller requests finer grids.
    pub pixel_error: f32,
    /// Dither between adjacent voxel levels when both are resident.
    /// Off by default so a level change costs one draw per instance.
    pub blend_levels: bool,
}
impl Voxlet {
    fn instance_seed(&self, entity: Entity) -> u32 {
        self.seed.unwrap_or_else(|| entity_seed(entity))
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

/// Derives the default sampling seed from the entity ID.
fn entity_seed(entity: Entity) -> u32 {
    let bits = entity.to_bits();
    (bits ^ (bits >> 32)) as u32
}

/// Chooses between triangles and voxels for a [`VoxletHandoff`] or for parts of a
/// `VoxletModel` baked with both.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxletHandoffMode {
    /// Change from triangles to voxels as the object gets smaller on screen.
    #[default]
    Auto,
    /// Always draw triangles.
    Mesh,
    /// Prefer voxels at every distance. Triangles can still appear while voxels load,
    /// when they don't fit in memory or when a handoff camera lacks voxel support.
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

/// Maximum screen-space scale in pixels per object-space unit at the grid centre.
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
/// geometry outside this subtree. Give each pair a distinct near subtree.
/// On removal or reassignment the next handoff update restores the old
/// root visibility and releases its fade tags. If both representations
/// survive, they become independent. See [`Self::for_camera`].
#[derive(Component)]
pub struct VoxletHandoff {
    /// The one camera controlling visibility for this pair, including its shadows.
    pub camera: Entity,
    /// Root of the matching source geometry. Its visibility belongs to this component.
    pub near: Entity,
    /// Select the projected size used for the switch and fade.
    pub metric: HandoffMetric,
    /// On-screen size halfway through the change, measured by [`HandoffMetric`] in
    /// physical pixels of the final image. With upscaling, the same threshold switches
    /// farther away than for a `VoxletModel`, which measures pixels before upscaling.
    pub switch_pixels: f32,
    /// Fractional margin on either side of a hard switch. Defaults to 0.1.
    pub hysteresis: f32,
    /// Full width of the transition, centred on `switch_pixels`. Zero uses
    /// a hard switch with hysteresis. A fade requires [`VoxletFadeMaterial`].
    pub fade_pixels: f32,
    /// Automatic selection or an explicit endpoint.
    pub mode: VoxletHandoffMode,
    share: u16,
    projected: Option<ProjectionSize>,
}
impl VoxletHandoff {
    /// Automatic handoff at a one-pixel finest voxel, with 10% hysteresis.
    pub fn for_camera(camera: Entity, near: Entity) -> Self {
        Self {
            camera,
            near,
            metric: HandoffMetric::FinestVoxel,
            switch_pixels: 1.,
            hysteresis: 0.1,
            fade_pixels: 0.,
            mode: VoxletHandoffMode::Auto,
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
    /// Fraction of samples assigned to the voxel field before testing for a hit.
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
            VoxletHandoffMode::Mesh => 0,
            VoxletHandoffMode::Voxels => u16::MAX,
            VoxletHandoffMode::Auto if fade && self.fade_pixels > 0. => {
                let t = (0.5 + (self.switch_pixels - px) / self.fade_pixels).clamp(0., 1.);
                (t * t * (3. - 2. * t) * u16::MAX as f32).round() as u16
            }
            VoxletHandoffMode::Auto => {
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

/// Whether to reuse unchanged shadows across frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadowCache {
    /// Cache shadows after two consecutive frames with the same inputs. Reuse them
    /// until those inputs change. Standalone voxlets and combined models each have
    /// a 64 MiB GPU memory budget shared across cameras.
    #[default]
    Auto,
    /// Draws all shadows every frame.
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
    /// Soft per-frame refinement budget in bytes. Defaults to 4 MiB.
    pub upload_bytes_per_frame: usize,
    /// Soft field and cut-table budget in bytes. Defaults to 128 MiB.
    /// Index buffers, per-view targets and shadow caches are separate.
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

/// Registers voxel assets, mesh transitions and deferred rendering.
pub struct VoxletsPlugin;
impl Plugin for VoxletsPlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<VoxletAsset>()
            .init_asset_loader::<Loader>()
            .init_asset_loader::<stream::StreamLoader>()
            .init_resource::<VoxletSettings>()
            .init_resource::<VoxletStreaming>()
            .add_systems(
                PostUpdate,
                handoff
                    .after(TransformSystems::Propagate)
                    .before(VisibilitySystems::VisibilityPropagate),
            );
        #[cfg(feature = "models")]
        meshlets::install(app);
        if app.get_sub_app(RenderApp).is_none() {
            return;
        }
        near::install(app);
        let render = app.sub_app_mut(RenderApp);
        render
            .init_resource::<prepare::Scene>()
            .init_resource::<prepare::Cache>()
            .init_resource::<VoxletStats>()
            .init_resource::<VoxletStreamStats>()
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
    meshes: Query<'w, 's, Has<MeshMaterial3d<VoxletFadeMaterial>>, With<Mesh3d>>,
    tags: Query<'w, 's, &'static mut MeshTag>,
    roots: Local<'s, ownership::Claims<Visibility>>,
    fades: Local<'s, ownership::Claims<MeshTag>>,
    commands: Commands<'w, 's>,
}

fn handoff(
    mut pairs: Query<(Entity, &Voxlet, &GlobalTransform, &mut VoxletHandoff)>,
    NearMeshes {
        children,
        meshes,
        mut tags,
        mut roots,
        mut fades,
        mut commands,
    }: NearMeshes,
    settings: Res<VoxletSettings>,
    cameras: HandoffCameras,
    assets: Res<Assets<VoxletAsset>>,
    device: Option<Res<bevy::render::renderer::RenderDevice>>,
    mut visibility: Query<&mut Visibility>,
) {
    let limit = device
        .as_ref()
        .map_or(usize::MAX, |d| prepare::binding_limit(&d.limits()));
    for (entity, vox, gt, mut pair) in &mut pairs {
        let Ok(near) = visibility.get_mut(pair.near) else {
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
            let grid = assets.get(&vox.asset)?.handoff_grid(&settings, limit)?;
            let clip = camera.clip_from_view() * cam.to_matrix().inverse() * gt.to_matrix();
            Some(ProjectionSize::measure(grid, clip, size.as_vec2()))
        })();
        pair.projected = projected;
        let mut share = pair.choose(true);
        let partial = |value| value != 0 && value != u16::MAX;
        // A subtree must relinquish depth as a unit. Keep the existing hard
        // switch if even one ordinary mesh lacks the complementary material.
        if partial(share) {
            let members = || std::iter::once(pair.near).chain(children.iter_descendants(pair.near));
            if members().any(|id| matches!(meshes.get(id), Ok(false))) {
                share = pair.choose(false);
            }
            if partial(share) {
                let tag = VoxletHandoff::tag(share, vox.instance_seed(entity))
                    | u32::from(cameras.get(pair.camera).is_ok_and(|(_, _, _, jitter)| {
                        settings.sampling_for(jitter) == VoxletSampling::Temporal
                    }));
                for id in members().filter(|&id| meshes.contains(id)) {
                    fades.apply(
                        id,
                        tags.get_mut(id).ok(),
                        MeshTag::with_type::<VoxletFade>(tag),
                        &mut commands,
                    );
                }
            }
        }
        pair.share = share;
        let next = if pair.showing_near() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        roots.apply(pair.near, Some(near), next, &mut commands);
    }
    roots.release(&mut visibility, &mut commands);
    fades.release(&mut tags, &mut commands);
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
    fn handoff_requires_a_bindable_encoded_fallback() {
        let fine = Grid {
            lower: Vec3::ZERO,
            dims: UVec3::splat(8),
            edge: 0.25,
        };
        let coarse = voxlets_core::cluster_grid(fine);
        let field = |grid| {
            Level::pack(
                grid,
                Fit::Scalar,
                [(
                    0,
                    [0xff00, 0x3c00, 0x3c000000, 0x3c000000, 1f32.to_bits(), 0],
                )],
            )
            .unwrap()
        };
        let asset =
            VoxletAsset::from(Voxels::exact([0; 16], vec![field(fine), field(coarse)]).unwrap());
        let mut settings = VoxletSettings {
            resident_bytes: 0,
            upload_bytes_per_frame: 0,
            ..default()
        };
        let mut limits = wgpu::Limits {
            max_buffer_size: 32,
            max_storage_buffer_binding_size: 64,
            ..default()
        };
        let grid =
            |s: &VoxletSettings, l: &wgpu::Limits| asset.handoff_grid(s, prepare::binding_limit(l));
        // The fine level alone exceeds this limit. The handoff still uses
        // its pixel scale, since the pinned coarse fallback fits exactly.
        assert_eq!(grid(&settings, &limits), Some(fine));
        limits.max_buffer_size = 31;
        assert_eq!(grid(&settings, &limits), None);
        limits.max_buffer_size = 64;
        limits.max_storage_buffer_binding_size = 31;
        assert_eq!(grid(&settings, &limits), None);
        settings.encoding = VoxletEncoding::Lossless;
        let encoded = voxlets_core::encoding::Profile::new(asset.data())
            .plan(&asset.data().levels()[1], 1, settings.encoding, false)
            .byte_len();
        assert!(encoded > 32);
        limits.max_storage_buffer_binding_size = 32;
        assert_eq!(grid(&settings, &limits), None);
        limits.max_storage_buffer_binding_size = encoded as u64;
        assert_eq!(grid(&settings, &limits), Some(fine));
    }

    #[test]
    fn automatic_handoff_uses_the_finest_cell() {
        let mut p = VoxletHandoff::for_camera(Entity::PLACEHOLDER, Entity::PLACEHOLDER);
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
            VoxletHandoff::new(Entity::PLACEHOLDER, Entity::PLACEHOLDER, 240.).with_fade(120.);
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
        p.mode = VoxletHandoffMode::Voxels;
        assert_eq!(p.choose(true), 65535);
        p.projected = None;
        assert_eq!(p.choose(true), 0);
    }
    #[test]
    fn ordinary_mesh_keeps_hysteresis() {
        let mut p =
            VoxletHandoff::new(Entity::PLACEHOLDER, Entity::PLACEHOLDER, 200.).with_fade(80.);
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
