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
    @location(1) near: vec4f,
    @location(2) far: vec4f,
}

// Pass the vertex shader's instance and vertex indices.
public fn box_corner(instance: u32, index: u32) -> Box {
    let corners = array<vec2f, 6>(
        vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(0., 1.), vec2f(1., 0.), vec2f(1., 1.),
    );
    let item = lists[list_start.x + instance];
    let corner = corners[index % 6u];
    let axis = index / 6u;
    var at = face_corner(items[item], axis, corner);
    if at.w == 0. {
        // Draw a rectangle around the box. No voxel is nearer than its depth.
        let rect = items[item].rect;
        let depth = clamp(items[item].nearest, 0., 1.);
        at = vec4f(mix(rect.xy, rect.zw, select(vec2f(0.), corner, axis == 0u)), depth, 1.);
    }
    // Shadow maps include voxels between the light and its near plane.
    let casts = (items[item].flags & CASTS) != 0u;
    let ray = line(items[item], at.xy, select(1., max(1., items[item].nearest), casts));
    return Box(at, item, ray.near, ray.far);
}

// The least width or height in pixels of boxes that are drawn face by face. That lets the GPU skip
// more hidden pixels than a flat rectangle, but takes longer in the vertex shader.
const FACES: f32 = 64.;

// A corner of one of the up to three faces of a box that point to the viewer, in clip space with a
// w of one. `axis` picks the face. All its corners are the same if neither face along that axis
// points to the viewer. W is zero in shadow maps, and for boxes that are small or reach the near
// plane.
fn face_corner(item: Instance, axis: u32, corner: vec2f) -> vec4f {
    let pixels = 0.5 * (item.rect.zw - item.rect.xy) * view.viewport.zw;
    let widest = max(pixels.x, pixels.y);
    if widest < FACES || (item.flags & CASTS) != 0u { return vec4f(0.); }

    // Extend the box by a fraction of a pixel to allow for rounding. Thin sides need more, because
    // a unit along them covers fewer pixels, but at most a quarter of the box.
    let size = item.edge * vec3f(item.dims);
    let middle = item.lower + 0.5 * size;
    let clip = view.clip * item.model;
    let center = clip * vec4f(middle, 1.);
    var half = 0.5 * size + 0.25 * length(size) / widest;
    for (var i = 0u; i < 3u; i++) {
        let moved = clip[i].xy * center.w - center.xy * clip[i].w;
        let pixels_per_unit = 0.5 * length(moved * view.viewport.zw) / (center.w * center.w);
        half[i] += min(0.25 / max(pixels_per_unit, 1e-20), 0.25 * size[i]);
    }
    let rows = transpose(clip);
    let near = rows[3] - rows[2];
    if dot(near, vec4f(middle, 1.)) <= dot(abs(near.xyz), half) { return vec4f(0.); }

    // Find the side of the box that the viewer is on. W is zero if all rays are parallel.
    let eye = item.inv * view.world[2];
    var side = sign(eye[axis]);
    if eye.w != 0. {
        let away = eye[axis] / eye.w - middle[axis];
        side = select(0., sign(away), abs(away) > half[axis]);
    }
    var signs = vec3f(0.);
    if side != 0. {
        signs[axis] = side;
        signs[(axis + 1u) % 3u] = 2. * corner.x - 1.;
        signs[(axis + 2u) % 3u] = 2. * corner.y - 1.;
    }
    let p = clip * vec4f(middle + signs * half, 1.);
    return vec4f(p.xyz / p.w, 1.);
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
    let hit = trace(item, Line(in.near, in.far), seed, stop, item.field);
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
    let hit = trace(item, Line(in.near, in.far), shadow_key(item, pixel), 0., item.field);
    if hit.offset == EMPTY { discard; }
    let clip = view.clip * item.model * vec4f(hit.pos, 1.);
    if clip.z < 0. { discard; }
    return min(clip.z / clip.w, 1.);
}
