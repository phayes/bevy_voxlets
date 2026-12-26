// Draw voxels with a shader of your own. Every part of a model is drawn as one box. Call
// `box_corner` in the vertex shader and `camera_hit` in the pixel shader, which traces a ray
// through the voxels inside. Shadow maps use `shadow_hit`.
import lodlets_core::scene::{CASTS, Instance, PAINTED_VOXELS};
import lodlets_core::surface::{Surface, VOXEL_PAINT, matte, painted};
import package::voxel_view::{Line, line, motion, trace, view};
import package::voxels::{
    EMPTY, PACKED, items, owns, sample_key, sample_normal, shadow_key, word,
};

@group(0) @binding(4) var depth_before: texture_depth_2d;
// Each draw reads indices into `items` from `lists`. `list_start.x` gives the offset into
// `lists` and `list_start.y` shifts the sampling pattern between frames.
@group(0) @binding(18) var<storage, read> lists: array<u32>;
@group(0) @binding(19) var<uniform> list_start: vec4u;

public struct Box {
    @builtin(position) at: vec4f,
    // Index into `items`.
    @location(0) @interpolate(flat) item: u32,
    // The pixel's ray. See `Line` in `voxel_view.wesl`. The corners have the same w, so these
    // change evenly across the image.
    @location(1) start: vec4f,
    @location(2) along: vec4f,
}

public fn box_corner(instance: u32, index: u32) -> Box {
    let corners = array<vec2f, 6>(
        vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(0., 1.), vec2f(1., 0.), vec2f(1., 1.),
    );
    let item = lists[list_start.x + instance];
    let rect = items[item].rect;
    // No voxel is nearer than this.
    let depth = clamp(items[item].nearest, 0., 1.);
    let xy = mix(rect.xy, rect.zw, corners[index]);
    // Shadow maps include voxels between the light and its near plane.
    let casts = (items[item].flags & CASTS) != 0u;
    let ray = line(items[item], xy, select(1., max(1., items[item].nearest), casts));
    return Box(vec4f(xy, depth, 1.), item, ray.start, ray.along);
}

public struct VoxelHit {
    // Write this as the pixel's depth.
    depth: f32,
    world: vec3f,
    // How far this point moved across the image since the last frame, as a fraction of its size.
    motion: vec2f,
    surface: Surface,
}

// The depth of what was drawn before the voxels, for `camera_hit`.
public fn drawn_depth(in: Box) -> f32 { return textureLoad(depth_before, vec2i(in.at.xy), 0); }

// Discards the pixel if the ray misses or something else draws the pixel. Rays stop at the
// depth `stop`, which saves time where something is in front. Pass 0 to trace all the way.
public fn camera_hit(in: Box, stop: f32) -> VoxelHit {
    let item = items[in.item];
    let phase = list_start.y;
    if !owns(item, in.at.xy, phase) { discard; }
    let seed = sample_key(item, in.at.xy, phase);
    let hit = trace(item, Line(in.start, in.along), seed, stop, item.field);
    if hit.offset == EMPTY { discard; }
    let place = item.model * vec4f(hit.pos, 1.);
    let clip = view.clip * place;
    if clip.z < 0. || clip.z > clip.w { discard; }

    let velocity = motion(item, hit, place);
    // Compact voxels start with their flags. If all have the same color, it comes next.
    var flags = 0u;
    if PACKED { flags = word(item.field); }
    let normal = sample_normal(hit, item, seed, flags, 0u);
    let color_at = select(hit.offset, item.field + 1u, PACKED && (flags & 1u) != 0u);
    var color = unpack4x8unorm(word(color_at)).xyz;
    if (item.flags & PAINTED_VOXELS) != 0u { color = painted(color, VOXEL_PAINT); }
    return VoxelHit(clip.z / clip.w, place.xyz, velocity, matte(color, normal));
}

// The depth to write to a shadow map. Discards the pixel if nothing casts a shadow there.
// Includes voxels between the light and its near plane, as for meshlets.
public fn shadow_hit(in: Box) -> f32 {
    let item = items[in.item];
    let pixel = in.at.xy;
    if !owns(item, pixel, 0u) { discard; }
    let hit = trace(item, Line(in.start, in.along), shadow_key(item, pixel), 0., item.field);
    if hit.offset == EMPTY { discard; }
    let clip = view.clip * item.model * vec4f(hit.pos, 1.);
    if clip.z < 0. { discard; }
    return min(clip.z / clip.w, 1.);
}
