// Draws voxels. This app treats everything that turns into voxels as leaves.
import package::gbuffer::{Output, store};
import package::thin::leaf;
import lodlets::draw::voxlets::{Box, VoxelHit, box_corner, camera_hit, drawn_depth, shadow_hit};

struct DepthOutput {
    @location(0) color: vec4f,
    @location(1) normal: vec4f,
    @location(2) motion: vec2f,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    return box_corner(instance, index);
}

// No voxel is nearer than its box, so the GPU can skip boxes behind other things.
@if(early_depth) @fragment @early_depth_test(less_equal)
fn camera(in: Box) -> DepthOutput { return output(camera_hit(in, 0.)); }
@if(!early_depth) @fragment
fn camera(in: Box) -> DepthOutput { return output(camera_hit(in, 0.)); }

// Stops rays at surfaces that are already drawn.
@if(early_depth) @fragment @early_depth_test(less_equal)
fn clipped(in: Box) -> DepthOutput { return output(camera_hit(in, drawn_depth(in))); }
@if(!early_depth) @fragment
fn clipped(in: Box) -> DepthOutput { return output(camera_hit(in, drawn_depth(in))); }

fn output(hit: VoxelHit) -> DepthOutput {
    let own = store(hit.surface, leaf.thin, hit.motion);
    return DepthOutput(own.color, own.normal, own.motion, hit.depth);
}

@if(early_depth) @fragment @early_depth_test(less_equal)
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
@if(!early_depth) @fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
