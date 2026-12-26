//! Bake, stream and draw mixed LODlets models with a caller-owned wgpu device.
//! See [`draw::Renderer`] and [`lodlets::ModelFile`] for the rendering and file interfaces.
#[cfg(test)]
extern crate self as lodlets_wgpu;
pub mod buffer;
pub mod draw;
pub mod far;
mod gpu;
mod meshlets;
pub mod readback;
mod shaders;
mod voxels;
pub use gpu::{
    GeneratedMesh, GeneratedModel, GeneratedPlacement, GpuLod, GpuModel, GpuSource, GpuSurface,
    GpuTables, Import, Importer, MeshletLimits, ModelBaker, ModelUpload, Region, TriangleCount,
    TriangleMaterial,
};
use lodlets::{
    Image, Material, MeshletSettings, ModelConfig, ModelLayout, ModelLod, ModelPlan, ModelScene,
    Part, Placement, SourceModel, Surface, ViewQuality, Wrap,
};
pub use lodlets_wesl;
pub use pecania;
#[doc(hidden)]
pub use shaders::SPLIT;
use shaders::{GATHER, SHRINK, TEXELS, UNPACKED};
use voxels::SHARE;
pub use voxels::bake;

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
