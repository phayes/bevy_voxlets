// Draw a combined model's voxels into Bevy's G-buffer and shadow maps.
import package::bevy::{DepthOutput, gbuffer};
import lodlets::draw::voxlets::{Box, VoxelHit, box_corner, camera_hit, drawn_depth, shadow_hit};
import lodlets::voxlets::items;
@if(recolor) import lodlets::scene::PAINTED_VOXELS;

// With the feature `recolor`, append an app's `recolor` to the compiled shader:
//     fn recolor(
//         color: vec3f, world: vec3f, normal: vec3f, custom: vec2u, values: array<vec4f, 4>,
//     ) -> vec3f
@if(recolor) @group(3) @binding(0) var<uniform> values: array<vec4f, 4>;

@vertex
fn corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    return box_corner(instance, index);
}

@if(early_depth) @fragment @early_depth_test(less_equal)
fn camera(in: Box) -> DepthOutput { return output(in, camera_hit(in, 0.)); }
@if(!early_depth) @fragment
fn camera(in: Box) -> DepthOutput { return output(in, camera_hit(in, 0.)); }

// Stops rays at surfaces that are already drawn.
@if(early_depth) @fragment @early_depth_test(less_equal)
fn clipped(in: Box) -> DepthOutput { return output(in, camera_hit(in, drawn_depth(in))); }
@if(!early_depth) @fragment
fn clipped(in: Box) -> DepthOutput { return output(in, camera_hit(in, drawn_depth(in))); }

fn output(in: Box, hit: VoxelHit) -> DepthOutput {
    let n = hit.surface.normal;
    @if(!recolor)
    let color = hit.surface.color;
    @if(recolor)
    var color = hit.surface.color;
    @if(recolor)
    if (items[in.item].flags & PAINTED_VOXELS) == 0u {
        color = max(recolor(color, hit.world, n, items[in.item].custom, values), vec3f());
    }
    let words = gbuffer(color, n, items[in.item].words);
    return DepthOutput(hit.depth, words, 1u, vec4f(n * 0.5 + 0.5, 1.), hit.motion);
}

@if(early_depth) @fragment @early_depth_test(less_equal)
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
@if(!early_depth) @fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
