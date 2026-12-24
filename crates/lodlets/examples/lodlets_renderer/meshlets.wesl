// Draws meshlets, with a shader of its own for leaves.
import package::gbuffer::{Output, store};
import package::thin::leaf;
import meshlets::corner::{
    Corner, ShadowCorner, casts_no_shadow, clamped_shadow_corner, corner, given_away, is_hole, motion,
    shadow_corner, surface,
};

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    return corner(instance, index);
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

@vertex
fn shadow(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> ShadowCorner {
    return shadow_corner(instance, index);
}

@fragment
fn shadow_tested(in: ShadowCorner) {
    if casts_no_shadow(in) { discard; }
}

// For GPUs that always cut off triangles in front of the near plane.
@vertex
fn shadow_clamped(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> ShadowCorner {
    return clamped_shadow_corner(instance, index);
}

@fragment
fn shadow_depth(in: ShadowCorner) -> @builtin(frag_depth) f32 {
    if casts_no_shadow(in) { discard; }
    return in.depth;
}
