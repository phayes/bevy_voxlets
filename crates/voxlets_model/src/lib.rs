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
mod config;
#[cfg(feature = "gpu")]
mod gpu;
mod import;
mod model;
mod plan;
mod tangents;
mod textures;

pub use config::{MeshletSettings, ModelConfig, Policy, Switch, TagPolicy, Use, VoxletSettings};
#[cfg(feature = "gpu")]
pub use gpu::{
    GeneratedMesh, GeneratedModel, GeneratedPlacement, GpuSource, GpuSurface, Import, Importer,
    Region, TriangleCount, TriangleMaterial,
};
pub use model::{Image, Material, Model, Placement, Scene, Surface};
pub use plan::{ModelPlan, Part, TagOrigin, divide};
