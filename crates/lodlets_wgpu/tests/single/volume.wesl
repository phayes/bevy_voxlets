// Draws voxels with a single light and no shadows.
import lodlets::draw::voxlets::{Box, VoxelHit, box_corner, camera_hit, drawn_depth, shadow_hit};

struct Output { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 }

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    return box_corner(instance, index);
}

@fragment
fn camera(in: Box) -> Output { return lit(camera_hit(in, 0.)); }

// Stops rays at surfaces that are already drawn.
@fragment
fn clipped(in: Box) -> Output { return lit(camera_hit(in, drawn_depth(in))); }

@fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }

fn lit(hit: VoxelHit) -> Output {
    let light = max(dot(hit.surface.normal, normalize(vec3f(0.4, 0.8, 0.5))), 0.);
    return Output(vec4f(hit.surface.color * (0.15 + 0.85 * light), 1.), hit.depth);
}
