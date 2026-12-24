// Draw the meshlets that `pick.wesl` selected with a shader of your own. Call `corner` in the
// vertex shader and `surface` in the pixel shader. Shadow maps use `shadow_corner`.
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX};
import package::drawing::{COLOR_MAP, NORMAL_MAP, PAINTED, TWO_SIDED};
import package::fetch::{batch, facing, source, vec3_at, vertices};
import package::mesh_view::{objects, previous, relinquished, view};
import lodlets_core::surface::{MESHLET_PAINT, Surface, painted, screen};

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
}

public fn corner(instance: u32, index: u32) -> Corner {
    let from_ = source(instance, index);
    if from_.vertex == NO_VERTEX {
        return Corner(NO_POSITION, vec3f(0.), vec3f(0.), vec2f(0.), vec3f(0.), vec4f(0.), 0u);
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
    if dot(own, own) <= 1e-20 { own = facing(from_.meshlet, index / 3u); }
    let normal = normalize(mirror * (sides * own));
    let along = (m * vec4f(vec3_at(at + 8u), 0.)).xyz;
    let tangent = along / max(length(along), 1e-30);
    return Corner(
        from_.own.clip_from_mesh * position, (object.world * inside).xyz, (object.previous * inside).xyz,
        vec2f(vertices[at + 3u], vertices[at + 4u]), normal, vec4f(tangent, vertices[at + 11u] * mirror),
        from_.own.tag,
    );
}

public struct ShadowCorner {
    @builtin(position) @invariant clip: vec4f,
    @location(0) uv: vec2f,
    // The depth to write after `clamped_shadow_corner`.
    @location(1) depth: f32,
    @location(2) @interpolate(flat) tag: u32,
}

public fn shadow_corner(instance: u32, index: u32) -> ShadowCorner {
    let from_ = source(instance, index);
    if from_.vertex == NO_VERTEX { return ShadowCorner(NO_POSITION, vec2f(0.), 0., 0u); }
    let at = 12u * from_.vertex;
    let clip = from_.own.clip_from_mesh * vec4f(vec3_at(at), 1.);
    return ShadowCorner(clip, vec2f(vertices[at + 3u], vertices[at + 4u]), clip.z, from_.own.tag);
}

// The same for GPUs that always cut off triangles in front of the near plane. The pixel
// shader must then write `depth`, or things close to the light cast wrong shadows.
public fn clamped_shadow_corner(instance: u32, index: u32) -> ShadowCorner {
    var out = shadow_corner(instance, index);
    out.clip.z = min(out.clip.z, 1.);
    return out;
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

// Reads the mesh's own material, using only its colour map and normal map. Samples textures,
// so call it before you discard anything.
public fn surface(in: Corner, front: bool) -> Surface {
    let own = textureSampleBias(colors, around, in.uv, batch.sharpness);
    let color = select(batch.color, batch.color * own, (batch.flags & COLOR_MAP) != 0u);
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
