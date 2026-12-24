//! Prepares tagged models for baking into meshlets and voxlets.
//!
//! [`Model`] reads a glTF file. [`ModelConfig`] holds the bake settings, usually from a
//! YAML file beside the model. [`ModelPlan`] combines the two, deciding which parts are
//! drawn as triangles, as voxels, or as both.
//!
//! ```no_run
//! use std::path::Path;
//! use voxlets_model::{Model, ModelConfig, ModelPlan};
//!
//! let path = Path::new("pine.glb");
//! let model = Model::load(path)?;
//! let (config, _) = ModelConfig::for_model(path)?;
//! let plan = ModelPlan::new(&model.scene, &config)?;
//! print!("{}", plan.describe(&model.scene));
//! # anyhow::Ok(())
//! ```
//!
//! `ModelBaker` then bakes the plan into a `GpuModel`, which is ready to draw. To keep the
//! result, turn it into a `ModelFile` and save that. These need the `gpu` feature, which is
//! on by default.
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
pub use model::{Image, Material, Model, Placement, Scene, Surface};
pub use plan::{ModelPlan, Part, TagOrigin, divide};
pub use voxlets_bake::{Fit, Vertex, Wrap};
