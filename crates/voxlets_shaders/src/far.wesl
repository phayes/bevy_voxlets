// Draw far meshes into Bevy's G-buffer.
import package::bevy::{Output, gbuffer};
import lodlets::far::{FarCorner, far_corner, far_motion, far_surface};
import meshlets::fetch::batch;

@vertex
fn corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> FarCorner {
    return far_corner(instance, index);
}

@fragment
fn far(in: FarCorner) -> Output {
    let own = far_surface(in);
    let n = own.normal;
    return Output(gbuffer(own.color, n, batch.words), 1u, vec4f(n * 0.5 + 0.5, 1.), far_motion(in));
}
