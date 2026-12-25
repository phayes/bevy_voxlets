//! Selects meshlets on the GPU and draws them with any wgpu renderer.
//!
//! A meshlet is a small group of neighbouring triangles. Every frame, the GPU picks the
//! meshlets that are in view and detailed enough for their size on screen, and skips those
//! hidden behind others. Your own shader then draws them.
//!
//! 1. Split each mesh into meshlets with Pecania's `Runtime::build_meshlet_lod`, and upload
//!    [`MeshletTables`] for it.
//! 2. Write a shader with the functions in the WESL module `meshlets::corner`, and compile it
//!    with [`shader_packages`].
//! 3. Bind the meshes with [`Meshes`](meshes::Meshes) and draw them with a
//!    [`Renderer`](renderer::Renderer).
//!
//! The example `meshlets_only` does all of this. To draw distant objects as voxels too, use the
//! `lodlets` crate instead.
#[cfg(feature = "gpu")]
pub mod draw;
#[cfg(feature = "gpu")]
pub mod hidden;
#[cfg(feature = "gpu")]
mod limits;
#[cfg(feature = "gpu")]
pub mod meshes;
#[cfg(feature = "gpu")]
pub mod plan;
#[cfg(feature = "gpu")]
pub mod renderer;
#[cfg(feature = "gpu")]
mod tables;
#[cfg(feature = "gpu")]
pub use limits::{GpuTables, MeshletLimits, MeshletTables, validate};
pub use lodlets_core::Vertex;
/// Splits meshes into meshlets. Use this version, because its types appear in this crate's
/// functions.
pub use pecania;

wesl_core::wesl_pkg!(pub meshlets);

/// The WESL packages that a shader needs to import from `meshlets`.
///
/// ```
/// let mut resolver = wesl::resolver::StandardResolver::new("my_shaders");
/// for package in meshlets::shader_packages() {
///     resolver.add_package(package);
/// }
/// ```
pub fn shader_packages() -> impl Iterator<Item = &'static wesl_core::StaticPackage> {
    [&lodlets_core::lodlets_core::PACKAGE, &meshlets::PACKAGE]
        .into_iter()
        .chain(pecania::shader_packages())
}

/// Marks meshlets whose triangles can't share vertices, once for each new mesh.
#[cfg(any(feature = "gpu", test))]
const MARK: &str = include_str!(concat!(env!("OUT_DIR"), "/mark.wgsl"));
/// Selects visible meshlets and checks previously hidden ones again after the first draw.
#[cfg(any(feature = "gpu", test))]
const PICK: &str = include_str!(concat!(env!("OUT_DIR"), "/pick.wgsl"));
/// Builds smaller depth maps for [`PICK`] to detect hidden meshlets. Supply reversed
/// depth, with 1 at the near plane and 0 in the distance.
#[cfg(any(feature = "gpu", test))]
const PYRAMID: &str = include_str!(concat!(env!("OUT_DIR"), "/pyramid.wgsl"));
/// Lists the objects of each crowd for [`PICK`].
#[cfg(any(feature = "gpu", test))]
const SPREAD: &str = include_str!(concat!(env!("OUT_DIR"), "/spread.wgsl"));

#[test]
fn shaders_validate() {
    for source in [MARK, PICK, PYRAMID, SPREAD] {
        let shader = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        let flags = naga::valid::ValidationFlags::all();
        naga::valid::Validator::new(flags, naga::valid::Capabilities::empty())
            .validate(&shader)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }
}
