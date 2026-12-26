//! Internal meshlets implementation for LODlets.
pub mod draw;
pub mod hidden;
mod limits;
pub mod meshes;
pub use lodlets::selection as plan;
mod tables;
pub use limits::{GpuTables, MeshletLimits, MeshletTables};
#[cfg(test)]
pub use lodlets::Vertex;
/// Splits meshes into meshlets. Use this version, because its types appear in this crate's
/// functions.
#[cfg(test)]
pub use pecania;

/// Marks meshlets whose triangles can't share vertices, once for each new mesh.
const MARK: &str = include_str!(concat!(env!("OUT_DIR"), "/meshlets/mark.wgsl"));
/// Selects visible meshlets and checks previously hidden ones again after the first draw.
const PICK: &str = include_str!(concat!(env!("OUT_DIR"), "/meshlets/pick.wgsl"));
/// Builds smaller depth maps for [`PICK`] to detect hidden meshlets. Supply reversed
/// depth, with 1 at the near plane and 0 in the distance.
const PYRAMID: &str = include_str!(concat!(env!("OUT_DIR"), "/meshlets/pyramid.wgsl"));
/// Lists the objects of each crowd for [`PICK`].
const SPREAD: &str = include_str!(concat!(env!("OUT_DIR"), "/meshlets/spread.wgsl"));

#[test]
fn shaders_validate() {
    for source in [MARK, PICK, PYRAMID, SPREAD] {
        let shader = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        if source == PICK {
            assert!(
                !shader.global_variables.iter().any(|(_, v)| {
                    v.binding
                        .as_ref()
                        .is_some_and(|b| b.group == 0 && b.binding == 13)
                }),
                "general selection must not bind a placement table"
            );
        }
        let flags = naga::valid::ValidationFlags::all();
        naga::valid::Validator::new(flags, naga::valid::Capabilities::empty())
            .validate(&shader)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    }
}
