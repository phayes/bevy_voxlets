// Feed meshlets selected by `pick.wesl` to Bevy's own material shaders. Output locations must
// match `VertexOutput` in Bevy's `prepass/io.wesl`.
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX};
import package::placement::Row;
import lodlets::layout::fetch::{Source, batch, facing, source, vec3_at, vertex_color, vertices};
import nibe_gpu::encoding::texture_format::unpack_rgb9e5ufloat;
@if(moving) import lodlets::layout::movement::{into_mesh, offset_before, offset_now};

@group(2) @binding(0) var<storage, read> table: array<Row>;

// With the feature `moving`, append an app's `displace` to the compiled shader:
//     fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f
// Keep this in sync with Bevy's prepass globals.
@if(moving) struct Globals { time: f32, delta_time: f32, frame_count: u32 }
@if(moving) @group(0) @binding(1) var<uniform> globals: Globals;

struct Corner {
    @builtin(position) @invariant clip: vec4f,
    @location(0) uv: vec2f,
    @location(2) normal: vec3f,
    @location(3) tangent: vec4f,
    @location(4) world: vec4f,
    @location(5) before: vec4f,
    @location(7) @interpolate(flat) row: u32,
}

@vertex
fn material_corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) corner: u32) -> Corner {
    return camera(source(instance, corner));
}

// Bevy expects this extra colour field only when `VERTEX_COLORS` is enabled.
struct ColoredCorner {
    @builtin(position) @invariant clip: vec4f,
    @location(0) uv: vec2f,
    @location(2) normal: vec3f,
    @location(3) tangent: vec4f,
    @location(4) world: vec4f,
    @location(5) before: vec4f,
    @location(7) @interpolate(flat) row: u32,
    @location(8) color: vec4f,
}

@vertex
fn colored_corner(
    @builtin(instance_index) instance: u32, @builtin(vertex_index) corner: u32,
) -> ColoredCorner {
    let from_ = source(instance, corner);
    let own = camera(from_);
    var color = vec3f(1.);
    if from_.vertex != NO_VERTEX { color = vertex_color(from_.vertex); }
    if batch.first_placement_color != 0u { color *= unpack_rgb9e5ufloat(table[from_.place].color); }
    return ColoredCorner(
        own.clip, own.uv, own.normal, own.tangent, own.world, own.before, own.row, vec4f(color, 1.),
    );
}

fn camera(from_: Source) -> Corner {
    var out: Corner;
    out.clip = NO_POSITION;
    if from_.vertex == NO_VERTEX { return out; }
    let at = 12u * from_.vertex;
    let position = vec4f(vec3_at(at), 1.);
    let m = table[from_.place].world;

    // Cofactors keep normals perpendicular to stretched surfaces. Correct their sign
    // for mirrored placements so they still point outwards.
    let turned = transpose(m);
    let sides = mat3x3f(
        cross(turned[1], turned[2]), cross(turned[2], turned[0]), cross(turned[0], turned[1]),
    );
    let mirror = select(1., -1., dot(turned[0], sides[0]) < 0.);
    var own = vec3_at(at + 5u);
    // Use the face normal for flat shading when a vertex has no normal.
    if dot(own, own) <= 1e-20 { own = facing(from_.meshlet, from_.triangle); }
    let along = vec4f(vec3_at(at + 8u), 0.) * m;

    out.clip = from_.own.clip_from_mesh * position;
    out.uv = vec2f(vertices[at + 3u], vertices[at + 4u]);
    out.normal = normalize(mirror * (sides * own));
    out.tangent = vec4f(along / max(length(along), 1e-30), vertices[at + 11u] * mirror);
    out.world = vec4f(position * m, 1.);
    out.before = vec4f(position * table[from_.place].previous, 1.);
    out.row = from_.place;
    @if(moving)
    if from_.own.strengths != 0u {
        let now = offset_now(from_.own, displace(out.world.xyz, from_.own.root, globals.time));
        let last_time = globals.time - globals.delta_time;
        let last = offset_before(from_.own, displace(out.before.xyz, from_.own.last_root, last_time));
        let inner = into_mesh(mat3x3f(turned[0], turned[1], turned[2]), now);
        out.clip = from_.own.clip_from_mesh * vec4f(position.xyz + inner, 1.);
        out.world += vec4f(now, 0.);
        out.before += vec4f(last, 0.);
    }
    return out;
}

struct Shadow {
    @builtin(position) @invariant clip: vec4f,
    @location(0) uv: vec2f,
    @location(4) world: vec4f,
    @location(6) depth: f32,
    @location(7) @interpolate(flat) row: u32,
}

fn shadow(instance: u32, corner: u32) -> Shadow {
    var out: Shadow;
    out.clip = NO_POSITION;
    let from_ = source(instance, corner);
    if from_.vertex == NO_VERTEX { return out; }
    let at = 12u * from_.vertex;
    let position = vec4f(vec3_at(at), 1.);
    out.clip = from_.own.clip_from_mesh * position;
    out.uv = vec2f(vertices[at + 3u], vertices[at + 4u]);
    out.world = vec4f(position * table[from_.place].world, 1.);
    @if(moving)
    if from_.own.strengths != 0u {
        let turned = transpose(table[from_.place].world);
        let now = offset_now(from_.own, displace(out.world.xyz, from_.own.root, globals.time));
        let inner = into_mesh(mat3x3f(turned[0], turned[1], turned[2]), now);
        out.clip = from_.own.clip_from_mesh * vec4f(position.xyz + inner, 1.);
        out.world += vec4f(now, 0.);
    }
    out.depth = out.clip.z;
    out.row = from_.place;
    return out;
}

@vertex
fn material_shadow(@builtin(instance_index) instance: u32, @builtin(vertex_index) corner: u32) -> Shadow {
    return shadow(instance, corner);
}

// For GPUs that always clip triangles at the near plane. Bevy's fragment shader then
// restores the depth.
@vertex
fn material_shadow_clamped(
    @builtin(instance_index) instance: u32, @builtin(vertex_index) corner: u32,
) -> Shadow {
    var out = shadow(instance, corner);
    out.clip.z = min(out.clip.z, 1.);
    return out;
}
