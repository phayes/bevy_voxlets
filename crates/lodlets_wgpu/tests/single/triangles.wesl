// Draws meshlets with a single light and no shadows.
import lodlets::surface::Surface;
import lodlets::draw::meshlets::{Corner, corner, given_away, is_hole, surface};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    return corner(instance, index);
}

// For triangles that cover all of their pixels.
@fragment
fn solid(in: Corner, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    return lit(surface(in, front));
}

// For triangles with holes, and for objects that fade out because they are tiny.
@fragment
fn tested(in: Corner, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let own = surface(in, front);
    if is_hole(own.alpha) || given_away(in) { discard; }
    return lit(own);
}

fn lit(own: Surface) -> vec4f {
    let light = max(dot(own.normal, normalize(vec3f(0.4, 0.8, 0.5))), 0.);
    return vec4f(own.color * (0.15 + 0.85 * light) + own.glow, 1.);
}
