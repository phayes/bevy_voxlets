// Encode bits of `custom` as RGB, or test how `surface` limits bright colours.
import lodlets::draw::meshlets::{Corner, given_away, moved_corner, rest, surface};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    let at = rest(instance, index);
    var out = moved_corner(at, vec3f(0.), vec3f(0.));
    // Pass the upper 16 bits through UVs to check that both shader stages agree.
    out.uv = vec2f(at.custom >> vec2u(16u));
    return out;
}

@fragment
fn solid(in: Corner, @builtin(front_facing) front: bool) -> @location(0) vec4f { return shown(in, front); }

@fragment
fn tested(in: Corner, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    if given_away(in) { discard; }
    return shown(in, front);
}

fn shown(in: Corner, front: bool) -> vec4f {
    if any(in.custom >> vec2u(16u) != vec2u(round(in.uv))) { return vec4f(1.); }
    if in.custom.x == 2u {
        // Halve the result so the display cannot hide a missing colour cap in `surface`.
        var bright = in;
        bright.color = vec3f(2.);
        return vec4f(0.5 * surface(bright, front).color, 1.);
    }
    return vec4f(vec3f(vec3u(in.custom & vec2u(1u), in.custom.x >> 31u)), 1.);
}
