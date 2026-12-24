// Build smaller depth images to check whether whole regions are hidden. Each pixel keeps
// the farthest depth in its region, which is the smallest value because depth runs from
// 1 at the near plane to 0 in the distance.
import nibe_gpu::sampling::depth_pyramid::depth_pyramid_reduce_texture_reversed;

@group(0) @binding(0) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(1) var depth: texture_depth_2d;
// Pixel offset of the image origin in the depth buffer.
@group(0) @binding(2) var<uniform> corner: vec4u;
@group(0) @binding(3) var source: texture_2d<f32>;

// Start with the full-resolution image.
@compute @workgroup_size(8, 8)
fn copy(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(destination)) { return; }
    textureStore(destination, id.xy, vec4f(textureLoad(depth, corner.xy + id.xy, 0)));
}

// Reduce the previous level to the next smaller size.
@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(destination)) { return; }
    textureStore(destination, id.xy, vec4f(depth_pyramid_reduce_texture_reversed(source, id.xy, 0u)));
}
