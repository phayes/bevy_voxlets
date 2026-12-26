// Moves whole objects towards the middle, by the full reach that the test gives them. Uses the
// same light as the example.
import lodlets::surface::Surface;
import lodlets::draw::meshlets::{Corner, given_away, is_hole, moved_corner, rest, surface};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    let at = rest(instance, index);
    // Must match `offset` in the test.
    let across = vec3f(select(2.5, -2.5, at.root.x > 0.), 0., 0.);
    let up = vec3f(0., select(2.5, -2.5, at.root.y > 0.), 0.);
    let offset = select(up, across, abs(at.root.x) > abs(at.root.y));
    return moved_corner(at, offset, offset);
}

@fragment
fn solid(in: Corner, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    return lit(surface(in, front));
}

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
