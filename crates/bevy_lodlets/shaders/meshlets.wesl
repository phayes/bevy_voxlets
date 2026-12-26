// Draw meshlets into Bevy's G-buffer with a plain matte surface.
import package::bevy::{Output, gbuffer};
import lodlets::surface::Surface;
import lodlets::draw::meshlets::{
    Corner, ShadowCorner, casts_no_shadow, clamped_shadow_corner, corner, given_away, is_hole, motion,
    plain_normal, shadow_corner, surface,
};
import lodlets::layout::fetch::batch;

@vertex
fn camera_corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    return corner(instance, index);
}

@vertex
fn shadow_only(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> ShadowCorner {
    return shadow_corner(instance, index);
}

// Pair this with `shadow_depth` on GPUs that always clip triangles at the near plane.
@vertex
fn shadow_clamped(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> ShadowCorner {
    return clamped_shadow_corner(instance, index);
}

// Solid surfaces allow an early depth check to skip hidden pixels.
@fragment
fn camera(in: Corner, @builtin(front_facing) front: bool) -> Output {
    return output(in, front, surface(in, front));
}

@fragment
fn camera_holes(in: Corner, @builtin(front_facing) front: bool) -> Output {
    let own = surface(in, front);
    if is_hole(own.alpha) || given_away(in) { discard; }
    return output(in, front, own);
}

fn output(in: Corner, front: bool, own: Surface) -> Output {
    // Ambient occlusion uses the original surface normal without normal map detail.
    let plain = plain_normal(in, front);
    return Output(gbuffer(own.color, own.normal, batch.words), 1u, vec4f(plain * 0.5 + 0.5, 1.), motion(in));
}

@fragment
fn shadow_holes(in: ShadowCorner) {
    if casts_no_shadow(in) { discard; }
}

@fragment
fn shadow_depth(in: ShadowCorner) -> @builtin(frag_depth) f32 {
    if casts_no_shadow(in) { discard; }
    return in.depth;
}
