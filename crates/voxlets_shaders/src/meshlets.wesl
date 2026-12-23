// Draws the meshlets that `pick.wesl` chose. One instance per meshlet.
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX, corner_vertex};
import pecania::meshlets::layout::Meshlet;
import package::drawing::{Batch, COLOR_MAP, NORMAL_MAP, Object, Placed, TWO_SIDED};
import package::fade::volume_pixel;
import package::scene::{Previous, View};
import package::surface::{gbuffer, screen};

@group(0) @binding(0) var<uniform> batch: Batch;
@group(0) @binding(1) var<storage, read> placed: array<Placed>;
@group(0) @binding(2) var<storage, read> visible: array<vec2u>;
@group(0) @binding(3) var<storage, read> objects: array<Object>;

@group(1) @binding(0) var<storage, read> placements: array<mat4x4f>;
@group(1) @binding(1) var<storage, read> meshlets: array<Meshlet>;
@group(1) @binding(2) var<storage, read> lists: array<u32>;
@group(1) @binding(3) var<storage, read> triangles: array<u32>;
// Twelve values each: position, texture position, normal, then tangent.
@group(1) @binding(4) var<storage, read> vertices: array<f32>;
@group(1) @binding(5) var colors: texture_2d<f32>;
@group(1) @binding(6) var normals: texture_2d<f32>;
@group(1) @binding(7) var around: sampler;

@group(2) @binding(0) var<uniform> view: View;
@group(2) @binding(1) var<uniform> previous: Previous;

struct Corner {
    @builtin(position) @invariant clip: vec4f,
    @location(0) world: vec3f,
    @location(1) before: vec3f,
    @location(2) uv: vec2f,
    @location(3) normal: vec3f,
    @location(4) tangent: vec4f,
    @location(5) @interpolate(flat) tag: u32,
}

// A corner of the mesh and where it belongs.
struct Source { own: Placed, vertex: u32 }

fn source(instance: u32, corner: u32) -> Source {
    let own = visible[batch.first_visible + instance];
    // Swap two corners where a mirror turned the triangle round.
    var k = corner;
    if placed[own.x].mirrored != 0u && k % 3u != 0u { k = 3u * (k / 3u) + 3u - k % 3u; }
    return Source(placed[own.x], corner_vertex(&lists, &triangles, meshlets[own.y], k));
}

fn vec3_at(i: u32) -> vec3f { return vec3f(vertices[i], vertices[i + 1u], vertices[i + 2u]); }

@vertex
fn camera_corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) corner: u32) -> Corner {
    let from_ = source(instance, corner);
    if from_.vertex == NO_VERTEX {
        return Corner(NO_POSITION, vec3f(0.), vec3f(0.), vec2f(0.), vec3f(0.), vec4f(0.), 0u);
    }
    let at = 12u * from_.vertex;
    let position = vec4f(vec3_at(at), 1.);
    let object = objects[from_.own.object];
    let placement = placements[from_.own.placement];
    let inside = placement * position;

    // The cofactors turn normals correctly even when the mesh is stretched. The sign keeps
    // them facing out when it's mirrored.
    let m = object.world * placement;
    let sides = mat3x3f(cross(m[1].xyz, m[2].xyz), cross(m[2].xyz, m[0].xyz), cross(m[0].xyz, m[1].xyz));
    let mirror = select(1., -1., dot(m[0].xyz, sides[0]) < 0.);
    let normal = normalize(mirror * (sides * vec3_at(at + 5u)));
    let along = (m * vec4f(vec3_at(at + 8u), 0.)).xyz;
    let tangent = along / max(length(along), 1e-30);
    return Corner(
        from_.own.clip_from_mesh * position, (object.world * inside).xyz, (object.previous * inside).xyz,
        vec2f(vertices[at + 3u], vertices[at + 4u]), normal, vec4f(tangent, vertices[at + 11u] * mirror),
        from_.own.tag,
    );
}

struct Shadow {
    @builtin(position) @invariant clip: vec4f,
    @location(0) uv: vec2f,
    @location(1) depth: f32,
    @location(2) @interpolate(flat) tag: u32,
}

fn shadow(instance: u32, corner: u32) -> Shadow {
    let from_ = source(instance, corner);
    if from_.vertex == NO_VERTEX { return Shadow(NO_POSITION, vec2f(0.), 0., 0u); }
    let at = 12u * from_.vertex;
    let clip = from_.own.clip_from_mesh * vec4f(vec3_at(at), 1.);
    return Shadow(clip, vec2f(vertices[at + 3u], vertices[at + 4u]), clip.z, from_.own.tag);
}

@vertex
fn shadow_corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) corner: u32) -> Shadow {
    return shadow(instance, corner);
}

// The same, for GPUs that always cut triangles at the near plane. Use `shadow_depth` with it.
@vertex
fn shadow_corner_clamped(@builtin(instance_index) instance: u32, @builtin(vertex_index) corner: u32) -> Shadow {
    var out = shadow(instance, corner);
    out.clip.z = min(out.clip.z, 1.);
    return out;
}

fn color_at(uv: vec2f) -> vec4f {
    let own = textureSample(colors, around, uv);
    return select(batch.color, batch.color * own, (batch.flags & COLOR_MAP) != 0u);
}

struct Output {
    @location(0) g: vec4u,
    @location(1) route: u32,
    @location(2) normal: vec4f,
    @location(3) motion: vec2f,
}

fn camera_color(uv: vec2f) -> vec4f {
    let own = textureSampleBias(colors, around, uv, batch.sharpness);
    return select(batch.color, batch.color * own, (batch.flags & COLOR_MAP) != 0u);
}

// Whether some copies leave pixels to voxels.
@id(1) override FADES: bool = false;

fn relinquished(clip: vec4f, tag: u32, phase: u32) -> bool {
    return FADES && volume_pixel(clip.xy, tag, phase);
}

// For solid surfaces, where the GPU can skip hidden pixels early.
@fragment
fn camera(in: Corner, @builtin(front_facing) front: bool) -> Output {
    let mapped = textureSampleBias(normals, around, in.uv, batch.sharpness).xyz * 2. - 1.;
    return surface(in, front, camera_color(in.uv), mapped);
}

@fragment
fn camera_holes(in: Corner, @builtin(front_facing) front: bool) -> Output {
    let color = camera_color(in.uv);
    let mapped = textureSampleBias(normals, around, in.uv, batch.sharpness).xyz * 2. - 1.;
    if color.w < batch.cutoff || relinquished(in.clip, in.tag, batch.phase) { discard; }
    return surface(in, front, color, mapped);
}

fn surface(in: Corner, front: bool, color: vec4f, mapped: vec3f) -> Output {
    // Like Bevy, use the tangent and normal as they were interpolated.
    var n = in.normal;
    if (batch.flags & NORMAL_MAP) != 0u {
        let across = in.tangent.w * cross(in.normal, in.tangent.xyz);
        n = mapped.x * batch.normal_scale * in.tangent.xyz + mapped.y * batch.normal_scale * across + mapped.z * n;
    }
    let side = select(1., -1., !front && (batch.flags & TWO_SIDED) != 0u);
    n = side * normalize(n);
    // Effects such as ambient occlusion use the surface without its small bumps.
    let plain = side * normalize(in.normal);
    let motion = screen(view.stable * vec4f(in.world, 1.)) - screen(previous.stable * vec4f(in.before, 1.));
    return Output(gbuffer(color.xyz, n, batch.surface), 1u, vec4f(plain * 0.5 + 0.5, 1.), motion);
}

@fragment
fn shadow_holes(in: Shadow) {
    if color_at(in.uv).w < batch.cutoff || relinquished(in.clip, in.tag, 0u) { discard; }
}

@fragment
fn shadow_depth(in: Shadow) -> @builtin(frag_depth) f32 {
    if color_at(in.uv).w < batch.cutoff || relinquished(in.clip, in.tag, 0u) { discard; }
    return in.depth;
}
