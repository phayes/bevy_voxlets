//! Selects meshlets on the GPU and draws them with any wgpu renderer.
//!
//! A meshlet is a small group of neighbouring triangles. Every frame, the GPU picks the
//! meshlets that are in view and detailed enough for their size on screen, and skips those
//! hidden behind others. Build them from a mesh with Pecania.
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
pub use limits::{MeshletLimits, MeshletTables, validate};

wesl_core::wesl_pkg!(pub meshlets);

/// Selects visible meshlets and checks previously hidden ones again after the first draw.
pub const PICK: &str = include_str!(concat!(env!("OUT_DIR"), "/pick.wgsl"));
/// Builds smaller depth maps for [`PICK`] to detect hidden meshlets. Supply reversed
/// depth, with 1 at the near plane and 0 in the distance.
pub const PYRAMID: &str = include_str!(concat!(env!("OUT_DIR"), "/pyramid.wgsl"));

#[test]
fn shaders_validate() {
    for source in [PICK, PYRAMID] {
        let shader = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        let flags = naga::valid::ValidationFlags::all();
        naga::valid::Validator::new(flags, naga::valid::Capabilities::empty())
            .validate(&shader)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }
}
