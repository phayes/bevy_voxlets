// Draw a combined model's voxels into Bevy's G-buffer and shadow maps.
import package::bevy::{DepthOutput, gbuffer};
import voxlets::hits::{Box, VoxelHit, box_corner, camera_hit, drawn_depth, shadow_hit};
import voxlets::voxels::items;

@vertex
fn corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    return box_corner(instance, index);
}

@fragment
fn camera(in: Box) -> DepthOutput { return output(in, camera_hit(in, 0.)); }

// Stops rays at surfaces that are already drawn.
@fragment
fn clipped(in: Box) -> DepthOutput { return output(in, camera_hit(in, drawn_depth(in))); }

fn output(in: Box, hit: VoxelHit) -> DepthOutput {
    let n = hit.surface.normal;
    let words = gbuffer(hit.surface.color, n, items[in.item].words);
    return DepthOutput(hit.depth, words, 1u, vec4f(n * 0.5 + 0.5, 1.), hit.motion);
}

@fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
