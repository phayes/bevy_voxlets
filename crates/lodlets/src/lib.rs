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
#[cfg(any(feature = "gpu", test))]
mod shaders;
mod tangents;
mod textures;

pub use config::{
    Lod, MeshletSettings, ModelConfig, Policy, SharedVoxels, TagPolicy, Use, VoxletSettings,
};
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
/// Used by this crate's own tests.
#[cfg(any(feature = "gpu", test))]
#[doc(hidden)]
pub use shaders::SPLIT;
#[cfg(any(feature = "gpu", test))]
use shaders::{GATHER, SHARE, SHRINK, TEXELS, UNPACKED};
pub use voxlets::bake::{Fit, KeepFilled, Mesh, Vertex, Wrap};

wesl_core::wesl_pkg!(pub lodlets);

/// The WESL packages that a shader needs to import from `lodlets`, `meshlets` and `voxlets`.
///
/// ```
/// let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
/// for package in lodlets::shader_packages() {
///     resolver.add_package(package);
/// }
/// ```
pub fn shader_packages() -> impl Iterator<Item = &'static wesl_core::StaticPackage> {
    std::iter::once(&lodlets::PACKAGE).chain(lodlets::PACKAGE.dependencies.iter().copied())
}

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
