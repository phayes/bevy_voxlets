// These layouts must match the leading fields of Bevy's ViewUniform and PreviousViewData.
struct View {
    clip:mat4x4f, stable:mat4x4f, world:mat4x4f, pose:mat4x4f,
    eye:mat4x4f, projection:mat4x4f, unproject:mat4x4f,
    camera:vec3f, exposure:f32,
    // Full view followed by this pass's viewport. Upscaling can make their sizes differ.
    whole:vec4f, viewport:vec4f,
}
struct Previous { eye:mat4x4f, clip:mat4x4f, stable:mat4x4f }
struct Instance {
    model:mat4x4f, inv:mat4x4f, old:mat3x4f, shift:u32, nearest:f32,
    rect:vec4f, lower:vec3f, edge:f32, dims:vec3u, flags:u32,
    seed:u32, phase:u32, material:vec2u,
}
// Show a combined model's voxels in `VOXEL_PAINT`. Standalone voxels use this bit
// for blending between voxel sizes.
const PAINTED_VOXELS:u32=2u;
// Give each part a distinct pattern during the switch to voxels.
fn part_seed(seed:u32,part:u32)->u32 { return seed^(part*0x9e3779b9u); }
// Use a different multiplier so equal part and placement indices don't cancel out.
fn placement_seed(seed:u32,placement:u32)->u32 { return seed^(placement*0x85ebca6bu); }
// Match the far mesh's pixel pattern in `owns`. Must agree with `ProxyHandoff::seed`.
fn far_seed(seed:u32,tag:u32)->u32 {
    let high=(seed*0x9e3779b9u)>>16u;
    return (high<<16u)|(high^((tag>>1u)&32767u));
}
