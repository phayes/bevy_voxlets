//! Shared sparse foliage LODs for Bevy's desktop deferred renderer.
//!
//! Add [`VoxletsPlugin`] after the normal Bevy plugins. See the `tree`
//! example for the camera's required prepasses. Assets can be supplied by
//! handle, loaded from `.voxlets` or built with the separate `voxlets_bake` crate.
#[cfg(feature = "bake")]
pub mod bake;
mod near;
pub use near::{FoliageFade, FoliageMaterial};
mod prepare;
mod render;
use bevy::{
    asset::{AssetLoader, LoadContext, io::Reader},
    camera::visibility::VisibilitySystems,
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    mesh::MeshTag,
    prelude::*,
    render::{ExtractSchedule, Render, RenderApp, RenderSystems},
    transform::TransformSystems,
};
pub use prepare::VoxletStats;
use std::sync::Arc;
pub use voxlets_core::{Fit, Grid, Level, Voxels};

#[derive(Asset, TypePath, Clone)]
pub struct VoxletAsset(Arc<Voxels>);
impl From<Voxels> for VoxletAsset {
    fn from(data: Voxels) -> Self {
        Self(Arc::new(data))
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

/// Optional single-camera near handoff. Put this component on the voxlet.
/// `near` is a separate sibling containing only the near foliage. Its
/// Visibility is managed by the plugin. Keep trunks and shared parents separate.
#[derive(Component)]
pub struct NearFoliage {
    pub camera: Entity,
    pub near: Entity,
    /// Projected diameter of the specimen's bounding sphere in physical pixels.
    pub switch_pixels: f32,
    pub hysteresis: f32,
    /// Full width of the transition, centred on `switch_pixels`. Zero uses
    /// a hard switch with hysteresis. A fade requires `FoliageMaterial`.
    pub fade_pixels: f32,
    pub mode: FoliageMode,
    share: u16,
    projected: Option<f32>,
}
impl NearFoliage {
    pub fn new(camera: Entity, near: Entity, switch_pixels: f32) -> Self {
        Self {
            camera,
            near,
            switch_pixels,
            hysteresis: 0.1,
            fade_pixels: 0.,
            mode: FoliageMode::Auto,
            share: 0,
            projected: None,
        }
    }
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
    pub fn projected_pixels(&self) -> Option<f32> {
        self.projected
    }
    fn tag(share: u16, seed: u32) -> u32 {
        ((share as u32) << 16) | ((seed ^ (seed >> 16)) << 1 & 0xfffe)
    }
    fn choose(&self, fade: bool) -> u16 {
        let Some(px) = self.projected else { return 0 };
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

/// GPU level residency. Coarsest levels remain pinned for visible assets.
/// The limits are soft for pinned levels. A single oversized refinement can
/// progress on an otherwise idle frame. Zero upload bytes pauses refinement.
#[derive(Resource, Clone, Copy)]
pub struct VoxletSettings {
    pub upload_bytes_per_frame: usize,
    pub resident_bytes: usize,
    /// Freeze the stochastic sequence for debugging or cameras without TAA.
    pub temporal_sampling: bool,
}
impl Default for VoxletSettings {
    fn default() -> Self {
        Self {
            upload_bytes_per_frame: 4 << 20,
            resident_bytes: 128 << 20,
            temporal_sampling: true,
        }
    }
}

pub struct VoxletsPlugin;
impl Plugin for VoxletsPlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<VoxletAsset>()
            .init_asset_loader::<Loader>()
            .init_resource::<VoxletSettings>()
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
    (&'static Camera, &'static GlobalTransform, &'static Msaa),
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
            let (camera, cam, msaa) = cameras.get(pair.camera).ok()?;
            if !camera.is_active || *msaa != Msaa::Off {
                return None;
            }
            let size = camera.physical_viewport_size()?;
            let grid = assets.get(&vox.asset)?.data().levels()[0].grid();
            let lo = grid.lower;
            let hi = grid.upper();
            let clip = camera.clip_from_view() * cam.to_matrix().inverse() * gt.to_matrix();
            let w = (clip * ((lo + hi) * 0.5).extend(1.)).w;
            if w <= 0. {
                return Some(f32::INFINITY);
            }
            Some((hi - lo).length() * clip.row(1).truncate().length() * size.y as f32 / (2. * w))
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
                    | u32::from(settings.temporal_sampling)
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
            p.projected = Some(pixels);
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
            p.projected = Some(pixels);
            p.share = p.choose(false);
            assert_eq!(p.share, want);
        }
    }
}
