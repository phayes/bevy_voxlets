//! Plan models, bake voxels, read and write [`.lodlets`](ModelFile) files and make LOD decisions without a device.
//! [`SourceModel`] holds authored geometry. [`Scene`] tracks placed objects between frames.
//! Enable `import` to load glTF and YAML, or `parallel` to bake on multiple CPU threads.
pub mod bounds;
mod config;
pub mod file;
mod fingerprint;
pub mod handoff;
pub mod ids;
#[cfg(feature = "import")]
mod import;
mod layout;
pub mod model;
pub mod places;
mod plan;
mod quality;
pub mod rules;
pub mod scene;
pub mod selection;
pub mod slices;
#[cfg(feature = "import")]
mod tangents;
mod textures;
pub mod tiles;
mod vertex;
pub mod view;
pub mod voxels;
pub mod walk;

pub use bake::{Fit, KeepFilled, Mesh, Wrap};
pub use config::{
    Lod, MeshletSettings, ModelConfig, Policy, SharedVoxels, TagPolicy, Use, VoxletSettings,
};
pub use file::{LevelEntry, ModelFile, StoredLevel, StoredVoxels, ranges};
#[cfg(feature = "import")]
pub use fingerprint::file_identity;
pub use ids::{GroupId, ObjectId, ViewId};
pub use layout::{ModelLayout, ModelLod, ModelMesh};
pub use model::{
    Image, Material, ModelScene, Placement, SourceModel, Surface, VOXEL_REFLECTANCE,
    VOXEL_ROUGHNESS,
};
pub use plan::{ModelPlan, Part, TagOrigin, divide};
pub use quality::{FarQuality, Quality, ViewQuality};
pub use rules::HandoffMode;
pub use scene::{Entry, Object, Scene};
pub use selection::MeshletLimits;
pub use vertex::Vertex;
pub use view::{Camera, FrameView, Pattern};
pub use voxels::bake;
