//! Bakes models into triangles for close views and voxels for greater distances, and draws
//! both together with any wgpu renderer.
//!
//! Load a glTF file with [`Model`] and its YAML settings with [`ModelConfig`].
//! Inspect the [`ModelPlan`] before baking to check which parts use meshlets
//! (small groups of triangles), voxels or both.
//!
//! ```no_run
//! use std::path::Path;
//! use lodlets::{Model, ModelConfig, ModelPlan};
//!
//! let path = Path::new("pine.glb");
//! let (config, _) = ModelConfig::for_model(path)?;
//! let model = Model::load(path, &config)?;
//! let plan = ModelPlan::new(&model.scene, &config)?;
//! print!("{}", plan.describe(&model.scene));
//! # anyhow::Ok(())
//! ```
//!
//! With the default `gpu` feature, use `ModelBaker` to bake the plan into a `GpuModel`
//! ready to draw. To save it, call `ModelBaker::read` and then `ModelFile::save`. Draw
//! models with the `draw` module.
mod config;
#[cfg(feature = "gpu")]
pub mod draw;
#[cfg(feature = "gpu")]
pub mod far;
mod fingerprint;
#[cfg(feature = "gpu")]
mod gpu;
mod import;
mod layout;
mod model;
mod plan;
mod quality;
mod tangents;
mod textures;

pub use config::{MeshletSettings, ModelConfig, Policy, TagPolicy, Use, VoxletSettings};
pub use fingerprint::file_identity;
#[cfg(feature = "gpu")]
pub use gpu::{
    GeneratedMesh, GeneratedModel, GeneratedPlacement, GpuLod, GpuModel, GpuSource, GpuSurface,
    GpuTables, Import, Importer, MeshletLimits, ModelBaker, ModelFile, ModelUpload, Region,
    TriangleCount, TriangleMaterial,
};
pub use layout::{ModelLayout, ModelLod, ModelMesh};
pub use model::{
    Image, Material, Model, Placement, Scene, Surface, VOXEL_REFLECTANCE, VOXEL_ROUGHNESS,
};
pub use plan::{ModelPlan, Part, TagOrigin, divide};
pub use quality::{FarQuality, Quality, ViewQuality};
pub use voxlets::bake::{Fit, Vertex, Wrap};

wesl_core::wesl_pkg!(pub lodlets);

/// Splits pixels between meshlets and voxels. Run `decide` once per camera before
/// `voxlets::LEVELS`. Both use the same bindings.
pub const SHARE: &str = include_str!(concat!(env!("OUT_DIR"), "/share.wgsl"));
/// Checks generated triangles and groups them into surfaces by material.
pub const GATHER: &str = include_str!(concat!(env!("OUT_DIR"), "/gather.wgsl"));
/// Separates positions from other vertex attributes before simplifying triangles.
pub const SPLIT: &str = include_str!(concat!(env!("OUT_DIR"), "/split.wgsl"));
/// Counts meshlets that failed to decode or contain invalid indices.
pub const UNPACKED: &str = include_str!(concat!(env!("OUT_DIR"), "/unpacked.wgsl"));
/// Copies a texture at full size or filters it to the next smaller mip level.
pub const SHRINK: &str = include_str!(concat!(env!("OUT_DIR"), "/shrink.wgsl"));
/// Combines colour and normal maps into pixels for the voxel baker.
pub const TEXELS: &str = include_str!(concat!(env!("OUT_DIR"), "/texels.wgsl"));

#[test]
fn shaders_validate() {
    for source in [SHARE, GATHER, SPLIT, UNPACKED, SHRINK, TEXELS] {
        let shader = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        let flags = naga::valid::ValidationFlags::all();
        naga::valid::Validator::new(flags, naga::valid::Capabilities::empty())
            .validate(&shader)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }
}
