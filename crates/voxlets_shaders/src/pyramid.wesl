// Makes smaller and smaller copies of a depth buffer. Each texel keeps the farthest depth of
// the area it covers, so that a few reads tell whether something is hidden. Depth is 1 at the
// near plane and 0 far away.
import nibe_gpu::sampling::depth_pyramid::depth_pyramid_reduce_texture_reversed;

@group(0) @binding(0) var destination: texture_storage_2d<r32float, write>;
@group(0) @binding(1) var depth: texture_depth_2d;
// The corner of the image inside the depth buffer.
@group(0) @binding(2) var<uniform> corner: vec4u;
@group(0) @binding(3) var source: texture_2d<f32>;

// Copies the image at full size.
@compute @workgroup_size(8, 8)
fn copy(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(destination)) { return; }
    textureStore(destination, id.xy, vec4f(textureLoad(depth, corner.xy + id.xy, 0)));
}

// Makes the next smaller copy.
@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(destination)) { return; }
    textureStore(destination, id.xy, vec4f(depth_pyramid_reduce_texture_reversed(source, id.xy, 0u)));
}
