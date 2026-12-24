// The first fields of Bevy's ViewUniform and PreviousViewData.
struct View {
    clip:mat4x4f, stable:mat4x4f, world:mat4x4f, pose:mat4x4f,
    eye:mat4x4f, projection:mat4x4f, unproject:mat4x4f,
    camera:vec3f, exposure:f32,
    // The whole view, then the part that this pass draws to. They differ under an upscaler.
    whole:vec4f, viewport:vec4f,
}
struct Previous { eye:mat4x4f, clip:mat4x4f, stable:mat4x4f }
struct Instance {
    model:mat4x4f, inv:mat4x4f, old:mat3x4f, shift:u32, nearest:f32,
    rect:vec4f, lower:vec3f, edge:f32, dims:vec3u, flags:u32,
    seed:u32, phase:u32, material:vec2u,
}
// Set in the flags of a combined model's voxels to show them in `VOXEL_PAINT`. For other voxels,
// this bit is part of the threshold for blending two levels.
const PAINTED_VOXELS:u32=2u;
// Gives each part of an object a seed of its own.
fn part_seed(seed:u32,part:u32)->u32 { return seed^(part*0x9e3779b9u); }
// Does the same for each placement in a part. The factor differs, because a placement and its
// part often have the same number.
fn placement_seed(seed:u32,placement:u32)->u32 { return seed^(placement*0x85ebca6bu); }
// Changes a seed so that `owns` uses the pattern in a far mesh's tag. The same as
// `ProxyHandoff::seed`.
fn far_seed(seed:u32,tag:u32)->u32 {
    let high=(seed*0x9e3779b9u)>>16u;
    return (high<<16u)|(high^((tag>>1u)&32767u));
}
