// Draw one instance for each meshlet selected by `pick.wesl`.
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX, corner_vertex, triangle_vertices};
import pecania::meshlets::layout::Meshlet;
import package::drawing::{Batch, COLOR_MAP, NORMAL_MAP, Object, PAINTED, Placed, TWO_SIDED};
import package::fade::volume_pixel;
import package::scene::{Previous, View};
import package::surface::{MESHLET_PAINT, gbuffer, painted, screen};

@if(!materials) @group(0) @binding(0) var<uniform> batch: Batch;
@if(!materials) @group(0) @binding(1) var<storage, read> placed: array<Placed>;
@if(!materials) @group(0) @binding(2) var<storage, read> visible: array<vec2u>;
@if(!materials) @group(0) @binding(3) var<storage, read> objects: array<Object>;
// Bevy's materials use groups 0 and 3 themselves.
@if(materials) @group(2) @binding(1) var<uniform> batch: Batch;
@if(materials) @group(2) @binding(2) var<storage, read> placed: array<Placed>;
@if(materials) @group(2) @binding(3) var<storage, read> visible: array<vec2u>;

@group(1) @binding(0) var<storage, read> placements: array<mat4x4f>;
@group(1) @binding(1) var<storage, read> meshlets: array<Meshlet>;
@group(1) @binding(2) var<storage, read> lists: array<u32>;
@group(1) @binding(3) var<storage, read> triangles: array<u32>;
// Twelve floats per vertex in order. Position uses three, UV two, normal three and tangent four.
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

// Placement, its row in `placed`, vertex index and meshlet index for one triangle corner.
struct Source { own: Placed, place: u32, vertex: u32, meshlet: u32 }

fn source(instance: u32, corner: u32) -> Source {
    let own = visible[batch.first_visible + instance];
    // Swap the last two corners to restore front faces after a reflection.
    var k = corner;
    if placed[own.x].mirrored != 0u && k % 3u != 0u { k = 3u * (k / 3u) + 3u - k % 3u; }
    return Source(placed[own.x], own.x, corner_vertex(&lists, &triangles, meshlets[own.y], k), own.y);
}

fn vec3_at(i: u32) -> vec3f { return vec3f(vertices[i], vertices[i + 1u], vertices[i + 2u]); }
fn largest(v: vec3f) -> f32 { return max(abs(v.x), max(abs(v.y), abs(v.z))); }

// Face normal in mesh coordinates. Only its direction matters.
fn facing(meshlet: u32, triangle: u32) -> vec3f {
    var corners = 12u * triangle_vertices(&lists, &triangles, meshlets[meshlet], triangle);
    // Saving can rotate the corner order. Always start at the lowest vertex index.
    let first = min(corners.x, min(corners.y, corners.z));
    if corners.y == first { corners = corners.yzx; } else if corners.z == first { corners = corners.zxy; }
    let a = vec3_at(corners.x);
    let x = vec3_at(corners.y) - a;
    let y = vec3_at(corners.z) - a;
    // Scale short edges before taking their cross product to avoid underflow.
    return cross(x / max(largest(x), 1e-37), y / max(largest(y), 1e-37));
}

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

    // Cofactors keep normals perpendicular to stretched surfaces. Correct their sign
    // for mirrored placements so they still point outwards.
    let m = object.world * placement;
    let sides = mat3x3f(cross(m[1].xyz, m[2].xyz), cross(m[2].xyz, m[0].xyz), cross(m[0].xyz, m[1].xyz));
    let mirror = select(1., -1., dot(m[0].xyz, sides[0]) < 0.);
    var own = vec3_at(at + 5u);
    // Use the face normal for flat shading when a vertex has no normal.
    if dot(own, own) <= 1e-20 { own = facing(from_.meshlet, corner / 3u); }
    let normal = normalize(mirror * (sides * own));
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

// Pair this with `shadow_depth` on GPUs that always clip triangles at the near plane.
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

// Locations match the order of Bevy's G-buffer targets.
struct Output {
    @location(2) g: vec4u,
    @location(3) route: u32,
    @location(0) normal: vec4f,
    @location(1) motion: vec2f,
}

fn camera_color(uv: vec2f) -> vec4f {
    let own = textureSampleBias(colors, around, uv, batch.sharpness);
    return select(batch.color, batch.color * own, (batch.flags & COLOR_MAP) != 0u);
}

// Enable when placements give pixels to voxels or fade out.
@id(1) override FADES: bool = false;

fn relinquished(clip: vec4f, tag: u32, phase: u32) -> bool {
    return FADES && volume_pixel(clip.xy, tag, phase);
}

// Solid surfaces allow an early depth check to skip hidden pixels.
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
    // Match Bevy by applying the normal map before normalizing the interpolated vectors.
    var n = in.normal;
    if (batch.flags & NORMAL_MAP) != 0u {
        let across = in.tangent.w * cross(in.normal, in.tangent.xyz);
        n = mapped.x * batch.normal_scale * in.tangent.xyz + mapped.y * batch.normal_scale * across + mapped.z * n;
    }
    let side = select(1., -1., !front && (batch.flags & TWO_SIDED) != 0u);
    n = side * normalize(n);
    // Ambient occlusion uses the original surface normal without normal map detail.
    let plain = side * normalize(in.normal);
    let motion = screen(view.stable * vec4f(in.world, 1.)) - screen(previous.stable * vec4f(in.before, 1.));
    let shown = select(color.xyz, painted(color.xyz, MESHLET_PAINT), (batch.flags & PAINTED) != 0u);
    return Output(gbuffer(shown, n, batch.surface), 1u, vec4f(plain * 0.5 + 0.5, 1.), motion);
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
