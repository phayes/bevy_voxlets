//! Draw detailed models at any distance with Bevy's desktop deferred renderer.
//!
//! Close up, a model is drawn as small groups of triangles (meshlets), with your own Bevy
//! materials. Farther away, sparse parts such as leaves turn into voxels, which keep the light
//! that passes between them. In the distance, one mesh can stand in for many models.
//!
//! Bake a glTF file with the `lodlets bake` command, add [`LodletsPlugin`] after Bevy's default
//! plugins and spawn a [`LodModel`]:
//!
//! ```
//! use bevy::prelude::*;
//! use bevy_lodlets::{LodModel, LodModelAsset};
//!
//! fn plant(mut commands: Commands, assets: Res<AssetServer>) {
//!     let tree: Handle<LodModelAsset> = assets.load("trees/linden.lodlets");
//!     for x in [-4., 4.] {
//!         commands.spawn((LodModel::new(tree.clone()), Transform::from_xyz(x, 0., 0.)));
//!     }
//! }
//! ```
//!
//! Cameras need depth, normal, motion vector and deferred prepasses, and no MSAA. Directional
//! lights can cast shadows.
//!
//! - Tags in the bake settings decide which parts turn into voxels. See [`models::ModelConfig`].
//! - [`LodModelMaterials`] replaces a model's materials.
//! - [`LodMovement`] moves triangles, for example in the wind.
//! - [`LodFarGroup`] draws the voxels of many distant models as one mesh.
//! - [`models`] can also bake inside your app, straight from GPU buffers.
//! - [`bake`] converts Bevy's meshes and images for the baker.
pub mod bake;
mod composite;
mod meshlets;
mod ranges;
mod settings;
mod shaders;

/// Tools to bake, save and load combined models for [`LodModel`].
pub use lodlets as models;
pub use lodlets::{
    FarQuality, Quality, ViewQuality,
    draw::{FarGroup, StreamStats as LodStreamStats, Streaming as LodStreaming},
};
pub use lodlets_core::rules::HandoffMode;
pub use meshlets::{
    CameraQuality, FadingMaterialPlugin, LodColorPlugin, LodColorValues, LodFarGroup, LodFarMember,
    LodModel, LodModelAsset, LodModelMaterials, LodModelSettings, LodModelStats, LodMovement,
    LodQuality, ShowRepresentations, SkipHiddenMeshlets,
};
#[doc(hidden)]
pub use meshlets::{MatteMeshlets, StepTimes};
pub use settings::{LodDrawSettings, LodSampling, ShadowCache};
pub use voxlets::{
    Fit, Grid, Level, StoredVoxels, Voxels,
    ranges::{FileRanges, MemoryRanges, RangeFuture, RangeSource},
};

use bevy::prelude::{App, Plugin};

/// Loads and draws [`LodModel`]s. Add it after Bevy's default plugins.
pub struct LodletsPlugin;

impl Plugin for LodletsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<LodDrawSettings>();
        meshlets::install(app);
    }
}
