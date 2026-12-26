// What all views read about an object.
public struct Row {
    // Transforms from object space to world space and back.
    world:mat4x4f, inverse:mat4x4f,
    // `world` in the last frame.
    previous:mat4x4f,
    // `custom` holds two unsigned integers supplied by the app for this object. `seed` varies the
    // pattern of missing pixels. `place` is where views remember the voxel size of the first part.
    custom:vec2u, seed:u32, place:u32,
}
// One box of voxels in one view.
public struct Instance {
    // `custom` holds two unsigned integers supplied by the app for this object.
    model:mat4x4f, inv:mat4x4f, old:mat3x4f, shift:u32, nearest:f32, custom:vec2u,
    rect:vec4f, lower:vec3f, edge:f32, dims:vec3u, flags:u32,
    // `field` is the voxel buffer offset in 32-bit words. The app supplies the same pair of
    // `words` for every object in this view.
    seed:u32, field:u32, words:vec2u,
}
// Set in an instance's flags to show its voxels in `VOXEL_PAINT`.
public const PAINTED_VOXELS:u32=2u;
// Set this flag to draw the samples left over after another set of voxels takes its share.
public const REST:u32=4u;
// Marks a shadow map instance. Its rays can start on the light side of the near plane.
public const CASTS:u32=8u;
// Optimise for rays that usually stop at the first voxel. This hint leaves the image unchanged.
public const SOLID:u32=16u;
// Give each part a distinct pattern during the switch to voxels.
public fn part_seed(seed:u32,part:u32)->u32 { return seed^(part*0x9e3779b9u); }
// Use a different multiplier so equal part and placement indices don't cancel out.
public fn placement_seed(seed:u32,placement:u32)->u32 { return seed^(placement*0x85ebca6bu); }
// Match the far mesh's pixel pattern in `owns`. Must agree with `far_seed` in `rules.rs`.
public fn far_seed(seed:u32,tag:u32)->u32 {
    let high=(seed*0x9e3779b9u)>>16u;
    return (high<<16u)|(high^((tag>>1u)&32767u));
}
// Match the pixel pattern of `leader` in `owns` but sample each part independently.
public fn follow(seed:u32,leader:u32)->u32 { return far_seed(seed,(leader^(leader>>16u))<<1u); }
