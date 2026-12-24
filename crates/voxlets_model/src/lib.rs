//! Bake a tagged model into triangles for close views and voxels for greater distances.
//!
//! Load a glTF file with [`Model`] and its YAML settings with [`ModelConfig`].
//! Inspect the [`ModelPlan`] before baking to check which parts use meshlets
//! (small groups of triangles), voxels or both.
//!
//! ```no_run
//! use std::path::Path;
//! use voxlets_model::{Model, ModelConfig, ModelPlan};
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
//! ready to draw. To save it, call `ModelBaker::read` and then `ModelFile::save`.
mod config;
mod fingerprint;
#[cfg(feature = "gpu")]
mod gpu;
mod import;
mod layout;
mod model;
mod plan;
mod tangents;
mod textures;

pub use config::{MeshletSettings, ModelConfig, Policy, TagPolicy, Use, VoxletSettings};
pub use fingerprint::file_identity;
#[cfg(feature = "gpu")]
pub use gpu::{
    GeneratedMesh, GeneratedModel, GeneratedPlacement, GpuLod, GpuModel, GpuSource, GpuSurface,
    GpuTables, Import, Importer, MeshletLimits, MeshletTables, ModelBaker, ModelFile, ModelUpload,
    Region, TriangleCount, TriangleMaterial,
};
pub use layout::{ModelLayout, ModelLod, ModelMesh};
pub use model::{
    Image, Material, Model, Placement, Scene, Surface, VOXEL_REFLECTANCE, VOXEL_ROUGHNESS,
};
pub use plan::{ModelPlan, Part, TagOrigin, divide};
pub use voxlets_bake::{Fit, Vertex, Wrap};
