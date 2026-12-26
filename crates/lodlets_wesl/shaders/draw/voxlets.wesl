// Draw voxels with a shader of your own. Every part of a model is drawn as one box. Call
// `box_corner` in the vertex shader and `camera_hit` in the pixel shader, which traces a ray
// through the voxels inside. Shadow maps use `shadow_hit`.
import package::scene::{CASTS, Instance, PAINTED_VOXELS};
import package::surface::{Surface, VOXEL_PAINT, matte, painted};
import package::layout::voxel_view::{Line, line, motion, trace, view};
import package::voxlets::{
    EMPTY, PACKED, items, owns, sample_key, sample_normal, shadow_key, word,
};

@group(0) @binding(4) var depth_before: texture_depth_2d;
// Each draw reads indices into `items` from `lists`. `list_start.x` gives the offset into
// `lists` and `list_start.y` shifts the sampling pattern between frames.
@group(0) @binding(18) var<storage, read> lists: array<u32>;
@group(0) @binding(19) var<uniform> list_start: vec4u;

public struct Box {
    @builtin(position) at: vec4f,
    // Index of the voxel box in `items`.
    @location(0) @interpolate(flat) item: u32,
    // Endpoints of the ray through this corner (see `Line` in `voxel_view.wesl`). All corners have
    // the same position w, so the GPU interpolates both endpoints linearly across the box.
    @location(1) near: vec4f,
    @location(2) far: vec4f,
}

// Pass the instance and vertex indices from the vertex shader to get a corner and its ray.
public fn box_corner(instance: u32, index: u32) -> Box {
    let corners = array<vec2f, 6>(
        vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(0., 1.), vec2f(1., 0.), vec2f(1., 1.),
    );
    let item = lists[list_start.x + instance];
    let corner = corners[index % 6u];
    let axis = index / 6u;
    var at = face_corner(items[item], axis, corner);
    if at.w == 0. {
        // Cover the box with one rectangle at its nearest depth so no visible voxel is hidden.
        let rect = items[item].rect;
        let depth = clamp(items[item].nearest, 0., 1.);
        at = vec4f(mix(rect.xy, rect.zw, select(vec2f(0.), corner, axis == 0u)), depth, 1.);
    }
    // Start rays at the spot or point light so voxels before its near plane can block the light.
    // Start parallel rays in front of the box.
    let casts = (items[item].flags & CASTS) != 0u;
    var ray = line(items[item], at.xy, select(1., max(1., items[item].nearest), casts));
    let light = view.world[2];
    if casts && light.w != 0. { ray.near = items[item].inv * light; }
    return Box(at, item, ray.near, ray.far);
}

// Draw individual faces when the larger screen dimension of the box reaches this many pixels. This
// costs more vertex work but lets the GPU skip more hidden pixels.
const FACES: f32 = 64.;

// Returns a clip-space corner with w = 1 for the face along `axis` that faces the viewer. If
// neither face is visible, all four corners coincide. A zero w tells the caller to draw a rectangle
// for shadow maps, small boxes and boxes that reach the near plane.
fn face_corner(item: Instance, axis: u32, corner: vec2f) -> vec4f {
    let pixels = 0.5 * (item.rect.zw - item.rect.xy) * view.viewport.zw;
    let widest = max(pixels.x, pixels.y);
    if widest < FACES || (item.flags & CASTS) != 0u { return vec4f(0.); }

    // Pad each axis separately so rounding does not cut off voxels on unevenly scaled objects.
    let size = item.edge * vec3f(item.dims);
    let middle = item.lower + 0.5 * size;
    let model = item.model;
    let scale = vec3f(length(model[0].xyz), length(model[1].xyz), length(model[2].xyz));
    let half = 0.5 * size + 0.25 * length(size * scale) / (widest * max(scale, vec3f(1e-20)));
    let clip = view.clip * model;
    let rows = transpose(clip);
    let near = rows[3] - rows[2];
    if dot(near, vec4f(middle, 1.)) <= dot(abs(near.xyz), half) { return vec4f(0.); }

    // Choose the face towards the eye. For parallel rays, eye.w is zero and the direction alone
    // determines the face.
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
    // Record hits between the light and its near plane at the closest depth (1).
    // Using z as the divisor there also avoids dividing by zero at the light.
    return clip.z / max(clip.z, clip.w);
}

// Application data, stable across the handoff.
public fn object_words(in: Box) -> vec2u { return items[in.item].custom; }
public fn view_words(in: Box) -> vec2u { return items[in.item].words; }
