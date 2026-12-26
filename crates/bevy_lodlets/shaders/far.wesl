// Draw far meshes into Bevy's G-buffer.
import package::bevy::{Output, gbuffer};
import lodlets::draw::far::{FarCorner, far_corner, far_motion, far_surface};
import lodlets::layout::fetch::batch;
@if(recolor) import lodlets::layout::drawing::PAINTED;

// See `model.wesl`.
@if(recolor) @group(3) @binding(0) var<uniform> values: array<vec4f, 4>;

@vertex
fn corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> FarCorner {
    return far_corner(instance, index);
}

@fragment
fn far(in: FarCorner) -> Output {
    let own = far_surface(in);
    let n = own.normal;
    @if(!recolor)
    let color = own.color;
    @if(recolor)
    var color = own.color;
    @if(recolor)
    if (batch.flags & PAINTED) == 0u {
        // Pass zeros for `custom` because a far mesh combines several models.
        color = max(recolor(color, in.world, n, vec2u(), values), vec3f());
    }
    return Output(gbuffer(color, n, batch.words), 1u, vec4f(n * 0.5 + 0.5, 1.), far_motion(in));
}
