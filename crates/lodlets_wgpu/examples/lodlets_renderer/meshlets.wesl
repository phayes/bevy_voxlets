// Draws meshlets that move in the wind, with a shader of its own for leaves.
import package::gbuffer::{Output, store};
import package::thin::leaf;
import package::wind::{sway, wind};
import lodlets::draw::meshlets::{
    Corner, ShadowCorner, casts_no_shadow, clamped, given_away, is_hole, motion, moved_corner,
    moved_shadow_corner, rest, surface,
};

// For things that never move, `corner(instance, index)` does all of this.
@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    let at = rest(instance, index);
    let now = sway(at.world, at.root, wind.time);
    // Where the wind had moved it in the last frame, for motion vectors.
    let last = sway(at.last_world, at.last_root, wind.last_time);
    return moved_corner(at, now, last);
}

// For triangles that cover all of their pixels.
@fragment
fn solid(in: Corner, @builtin(front_facing) front: bool) -> Output {
    return store(surface(in, front), 0., motion(in));
}

// For triangles with holes, and for those that are turning into voxels.
@fragment
fn tested(in: Corner, @builtin(front_facing) front: bool) -> Output {
    let own = surface(in, front);
    if is_hole(own.alpha) || given_away(in) { discard; }
    return store(own, 0., motion(in));
}

// The same for leaves, which let light through and have a lighter line along the middle.
@fragment
fn leaf_solid(in: Corner, @builtin(front_facing) front: bool) -> Output {
    var own = surface(in, front);
    own.color *= vein(in.uv);
    return store(own, leaf.thin, motion(in));
}

@fragment
fn leaf_tested(in: Corner, @builtin(front_facing) front: bool) -> Output {
    var own = surface(in, front);
    if is_hole(own.alpha) || given_away(in) { discard; }
    own.color *= vein(in.uv);
    return store(own, leaf.thin, motion(in));
}

fn vein(uv: vec2f) -> f32 { return 1. + leaf.vein * (1. - smoothstep(0., 0.06, abs(uv.x - 0.5))); }

fn swaying_shadow(instance: u32, index: u32) -> ShadowCorner {
    let at = rest(instance, index);
    return moved_shadow_corner(at, sway(at.world, at.root, wind.time));
}

@vertex
fn shadow(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> ShadowCorner {
    return swaying_shadow(instance, index);
}

@fragment
fn shadow_tested(in: ShadowCorner) {
    if casts_no_shadow(in) { discard; }
}

// For GPUs that always cut off triangles in front of the near plane.
@vertex
fn shadow_clamped(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> ShadowCorner {
    return clamped(swaying_shadow(instance, index));
}

@fragment
fn shadow_depth(in: ShadowCorner) -> @builtin(frag_depth) f32 {
    if casts_no_shadow(in) { discard; }
    return in.depth;
}
