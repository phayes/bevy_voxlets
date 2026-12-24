//! What the meshlet and voxel renderers of LODlets must do in the same way.
//!
//! Both draw parts of the same picture, so they have to agree on what a camera sees and on
//! which of them draws each sample. An app normally gets everything here through the
//! `meshlets`, `voxlets` or `lodlets` crate.
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod ids;
#[cfg(feature = "gpu")]
pub mod readback;
pub mod rules;
pub mod view;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4};

wesl_core::wesl_pkg!(pub lodlets_core);

/// One vertex of a mesh. Bakers and shaders read them tightly packed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Vertex {
    pub position: Vec3,
    pub uv: Vec2,
    /// Zero selects the geometric normal.
    pub normal: Vec3,
    /// The direction in which `uv.x` grows, then 1 or -1 for the direction of `uv.y`. Only
    /// normal maps need it.
    pub tangent: Vec4,
}

impl Vertex {
    pub fn at(position: Vec3) -> Self {
        Self {
            position,
            ..Default::default()
        }
    }
}

/// WESL source of the `fade` shader module, for programs that can't link the shader package.
/// It imports nothing, so you can append it to another module.
pub const FADE: &str = include_str!("../shaders/fade.wesl");
