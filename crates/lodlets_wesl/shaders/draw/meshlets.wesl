// Draw the meshlets that `pick.wesl` selected with a shader of your own. Call `corner` in the
// vertex shader and `surface` in the pixel shader. Shadow maps use `shadow_corner`. To move
// vertices, start with `rest` instead.
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX};
import package::layout::drawing::{COLOR_MAP, NORMAL_MAP, PAINTED, Placed, TWO_SIDED};
import package::layout::fetch::{Source, batch, facing, source, vec3_at, vertex_color, vertices};
import package::layout::movement::{into_mesh, offset_before, offset_now};
import package::layout::mesh_view::{objects, previous, relinquished, view};
import package::surface::{MESHLET_PAINT, Surface, painted, screen};

// One transform per placement, followed by optional tints, one per matrix column.
@group(1) @binding(0) var<storage, read> placements: array<mat4x4f>;
@group(1) @binding(5) var colors: texture_2d<f32>;
@group(1) @binding(6) var normals: texture_2d<f32>;
@group(1) @binding(7) var around: sampler;

public struct Corner {
    // The pixel's position and depth in the pixel shader.
    @builtin(position) @invariant clip: vec4f,
    @location(0) world: vec3f,
    // Where this point was in the last frame, in world space.
    @location(1) before: vec3f,
    @location(2) uv: vec2f,
    @location(3) normal: vec3f,
    // The direction in which `uv.x` grows, then the handedness of the normal map.
    @location(4) tangent: vec4f,
    // Identifies the pixels that something else draws. See `given_away`.
    @location(5) @interpolate(flat) tag: u32,
    // Linear RGB multiplier from the vertex and placement, with white for either missing
    // colour. Channels may exceed 1. `surface` already applies this multiplier.
    @location(6) color: vec3f,
    // Two unsigned integers supplied by the app for this object.
    @location(7) @interpolate(flat) custom: vec2u,
}

public fn corner(instance: u32, index: u32) -> Corner {
    return corner_from(source(instance, index), vec3f(0.), vec3f(0.), vec3f(0.));
}

// A vertex before your shader moves it. See `rest`.
public struct Rest {
    // Its position in the world, and the origin of its object.
    world: vec3f,
    root: vec3f,
    // The same in the last frame.
    last_world: vec3f,
    last_root: vec3f,
    // Two unsigned integers supplied by the app for this object.
    custom: vec2u,
    own: Source,
}

// Reads a vertex that you want to move, for example in the wind. Work out how far it moves, then
// call `moved_corner`, or `moved_shadow_corner` for shadow maps.
//
// Neighbouring triangles don't always share vertices, so calculate the movement only from the
// position, the time and values that are the same for the whole object. Anything else can open
// cracks. Set the object's `reach` too, because without it nothing moves.
public fn rest(instance: u32, index: u32) -> Rest {
    let own = source(instance, index);
    if own.vertex == NO_VERTEX { return Rest(vec3f(0.), vec3f(0.), vec3f(0.), vec3f(0.), vec2u(0u), own); }
    let inside = placements[own.own.placement] * vec4f(vec3_at(12u * own.vertex), 1.);
    let object = objects[own.own.object];
    return Rest(
        (object.world * inside).xyz, own.own.root, (object.previous * inside).xyz, own.own.last_root,
        object.custom, own,
    );
}

// Moves a vertex by an offset in world units. Pass the offset that it had in the last frame as
// `last`, for motion vectors. Longer offsets than the object's `reach` get shorter. Normals stay
// as they are.
public fn moved_corner(at: Rest, now: vec3f, last: vec3f) -> Corner {
    let own = at.own.own;
    let offset = offset_now(own, now);
    return corner_from(at.own, in_mesh(own, offset), offset, offset_before(own, last));
}

fn in_mesh(own: Placed, offset: vec3f) -> vec3f {
    let m = objects[own.object].world * placements[own.placement];
    return into_mesh(mat3x3f(m[0].xyz, m[1].xyz, m[2].xyz), offset);
}

// Pass one offset in mesh space, then the same one in world space, then the last frame's.
fn corner_from(from_: Source, inner: vec3f, now: vec3f, last: vec3f) -> Corner {
    if from_.vertex == NO_VERTEX {
        return Corner(NO_POSITION, vec3f(0.), vec3f(0.), vec2f(0.), vec3f(0.), vec4f(0.), 0u, vec3f(0.), vec2u(0u));
    }
    let at = 12u * from_.vertex;
    let position = vec4f(vec3_at(at), 1.);
    let object = objects[from_.own.object];
    let placement = placements[from_.own.placement];
    let inside = placement * position;

    // Cofactors keep normals perpendicular to stretched surfaces. Correct their sign
    // for mirrored placements so they still point outwards.
    let m = object.world * placement;
    let sides = mat3x3f(cross(m[1].xyz, m[2].xyz), cross(m[2].xyz, m[0].xyz), cross(m[0].xyz, m[1].xyz));
    let mirror = select(1., -1., dot(m[0].xyz, sides[0]) < 0.);
    var own = vec3_at(at + 5u);
    // Use the face normal for flat shading when a vertex has no normal.
    if dot(own, own) <= 1e-20 { own = facing(from_.meshlet, from_.triangle); }
    let normal = normalize(mirror * (sides * own));
    let along = (m * vec4f(vec3_at(at + 8u), 0.)).xyz;
    let tangent = along / max(length(along), 1e-30);
    return Corner(
        from_.own.clip_from_mesh * vec4f(position.xyz + inner, 1.), (object.world * inside).xyz + now,
        (object.previous * inside).xyz + last, vec2f(vertices[at + 3u], vertices[at + 4u]), normal, vec4f(tangent, vertices[at + 11u] * mirror),
        from_.own.tag, vertex_color(from_.vertex) * placement_color(from_.own.placement),
        object.custom,
    );
}

fn placement_color(placement: u32) -> vec3f {
    if batch.first_placement_color == 0u { return vec3f(1.); }
    return placements[batch.first_placement_color + placement / 4u][placement % 4u].xyz;
}

public struct ShadowCorner {
    @builtin(position) @invariant clip: vec4f,
    @location(0) uv: vec2f,
    // The depth to write after `clamped_shadow_corner`.
    @location(1) depth: f32,
    @location(2) @interpolate(flat) tag: u32,
}

public fn shadow_corner(instance: u32, index: u32) -> ShadowCorner {
    return shadow_from(source(instance, index), vec3f(0.));
}

// Moves a vertex like `moved_corner`. Pass the same offset, or things don't match their shadows.
public fn moved_shadow_corner(at: Rest, now: vec3f) -> ShadowCorner {
    return shadow_from(at.own, in_mesh(at.own.own, offset_now(at.own.own, now)));
}

fn shadow_from(from_: Source, inner: vec3f) -> ShadowCorner {
    if from_.vertex == NO_VERTEX { return ShadowCorner(NO_POSITION, vec2f(0.), 0., 0u); }
    let at = 12u * from_.vertex;
    let clip = from_.own.clip_from_mesh * vec4f(vec3_at(at) + inner, 1.);
    return ShadowCorner(clip, vec2f(vertices[at + 3u], vertices[at + 4u]), clip.z, from_.own.tag);
}

// Prepares a corner for GPUs that always cut off triangles in front of the near plane. The
// pixel shader must then write `depth`, or things close to the light cast wrong shadows.
public fn clamped(corner: ShadowCorner) -> ShadowCorner {
    var out = corner;
    out.clip.z = min(out.clip.z, 1.);
    return out;
}

// The same as `clamped(shadow_corner(..))`.
public fn clamped_shadow_corner(instance: u32, index: u32) -> ShadowCorner {
    return clamped(shadow_corner(instance, index));
}

// Whether voxels draw this pixel instead, or the object is fading out there. Discard it then.
// Every pixel shader for things that can fade must check this.
public fn given_away(in: Corner) -> bool { return relinquished(in.clip, in.tag, batch.phase); }

// The same for shadow maps, which also leave out the holes of masked materials.
public fn casts_no_shadow(in: ShadowCorner) -> bool {
    var alpha = batch.color.w;
    let own = textureSample(colors, around, in.uv).w;
    if (batch.flags & COLOR_MAP) != 0u { alpha *= own; }
    return is_hole(alpha) || relinquished(in.clip, in.tag, 0u);
}

// Whether a masked material leaves out a pixel with this opacity.
public fn is_hole(alpha: f32) -> bool { return alpha < batch.cutoff; }

// Reads the material's colour and normal maps. Multiplies the material, vertex and placement
// colours before capping each RGB channel at 1. Call this before any `discard` so texture
// sampling can use neighbouring pixels.
public fn surface(in: Corner, front: bool) -> Surface {
    let own = textureSampleBias(colors, around, in.uv, batch.sharpness);
    var color = select(batch.color, batch.color * own, (batch.flags & COLOR_MAP) != 0u);
    color = vec4f(min(color.xyz * in.color, vec3f(1.)), color.w);
    let mapped = textureSampleBias(normals, around, in.uv, batch.sharpness).xyz * 2. - 1.;

    // Match Bevy by applying the normal map before normalizing the interpolated vectors.
    var n = in.normal;
    if (batch.flags & NORMAL_MAP) != 0u {
        let across = in.tangent.w * cross(in.normal, in.tangent.xyz);
        n = mapped.x * batch.normal_scale * in.tangent.xyz + mapped.y * batch.normal_scale * across + mapped.z * n;
    }
    let shown = select(color.xyz, painted(color.xyz, MESHLET_PAINT), (batch.flags & PAINTED) != 0u);
    return Surface(
        shown, color.w, side(front) * normalize(n), batch.roughness, batch.metallic, batch.reflectance, 1.,
        batch.glow,
    );
}

// The surface's normal without the detail of its normal map.
public fn plain_normal(in: Corner, front: bool) -> vec3f { return side(front) * normalize(in.normal); }

fn side(front: bool) -> f32 { return select(1., -1., !front && (batch.flags & TWO_SIDED) != 0u); }

// How far this point moved across the image since the last frame, as a fraction of its size.
public fn motion(in: Corner) -> vec2f {
    return screen(view.stable * vec4f(in.world, 1.)) - screen(previous.stable * vec4f(in.before, 1.));
}

// Application data, stable across the handoff.
public fn object_words(in: Corner) -> vec2u { return in.custom; }
public fn view_words(in: Corner) -> vec2u { return batch.words; }
