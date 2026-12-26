// Draws far meshes, which replace the voxels of many trees at once.
import package::gbuffer::{Output, store};
import package::thin::leaf;
import lodlets::draw::far::{FarCorner, far_corner, far_motion, far_surface};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> FarCorner {
    return far_corner(instance, index);
}

@fragment
fn camera(in: FarCorner) -> Output { return store(far_surface(in), leaf.thin, far_motion(in)); }
