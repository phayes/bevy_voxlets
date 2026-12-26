//! Voxel storage, baking and rendering for combined models.
pub use lodlets::{places, slices, voxels::*};
pub mod draw;
mod pool;
mod shaders;
pub mod streamer;
use shaders::*;
pub const SHARE: &str = include_str!(concat!(env!("OUT_DIR"), "/voxels/share.wgsl"));

/// Upload validated baking inputs or generate a field on a device.
pub mod bake {
    use anyhow::{Result, ensure};
    use bytemuck::{Pod, Zeroable};
    use glam::Vec3;
    pub use lodlets::bake::*;
    mod gpu;
    pub use gpu::*;
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shaders_validate() {
        for source in [TREE, SORT, FIELD, ENCODE, BAKE, BAKE_RAYS, LEVELS, SPREAD] {
            let shader = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
            let flags = naga::valid::ValidationFlags::all();
            naga::valid::Validator::new(flags, naga::valid::Capabilities::RAY_QUERY)
                .validate(&shader)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        }
    }
}
