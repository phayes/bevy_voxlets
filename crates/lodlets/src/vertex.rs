use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4};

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
