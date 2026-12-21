//! Shared sparse foliage LODs for Bevy's desktop deferred renderer.
//!
//! Add [`VoxletsPlugin`] after the normal Bevy plugins. See the `grove`
//! example for the camera's required prepasses. Assets can be supplied by
//! handle, loaded from `.voxlets` or built with the separate `voxlets_bake` crate.
#[cfg(feature = "bake")]
pub mod bake;
mod prepare;
mod render;
use bevy::{
    asset::{AssetLoader, LoadContext, io::Reader},
    camera::visibility::VisibilitySystems,
    core_pipeline::prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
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
#[derive(Component, Clone)]
#[require(Transform, Visibility)]
pub struct Voxlet {
    pub asset: Handle<VoxletAsset>,
    pub seed: Option<u32>,
    /// Model-space lateral displacement per unit of local height.
    pub bend: f32,
    pub cast_shadows: bool,
    /// Maximum projected cell edge in pixels. Smaller requests finer grids.
    pub pixel_error: f32,
}
impl Voxlet {
    pub fn new(asset: Handle<VoxletAsset>) -> Self {
        Self {
            asset,
            seed: None,
            bend: 0.,
            cast_shadows: true,
            pixel_error: 1.5,
        }
    }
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
    showing_near: bool,
}
impl NearFoliage {
    pub fn new(camera: Entity, near: Entity, switch_pixels: f32) -> Self {
        Self {
            camera,
            near,
            switch_pixels,
            hysteresis: 0.1,
            showing_near: true,
        }
    }
    pub fn showing_near(&self) -> bool {
        self.showing_near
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
        let Some(render) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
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

fn handoff(
    mut pairs: Query<(&Voxlet, &GlobalTransform, &mut NearFoliage)>,
    cameras: HandoffCameras,
    assets: Res<Assets<VoxletAsset>>,
    mut visibility: Query<&mut Visibility>,
) {
    for (vox, gt, mut pair) in &mut pairs {
        let Ok(mut near) = visibility.get_mut(pair.near) else {
            pair.showing_near = false;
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
        let margin = pair.hysteresis.clamp(0., 0.95);
        let limit = pair.switch_pixels
            * if pair.showing_near {
                1. - margin
            } else {
                1. + margin
            };
        pair.showing_near = projected.is_none_or(|pixels| pixels >= limit);
        let next = if pair.showing_near {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *near != next {
            *near = next;
        }
    }
}
