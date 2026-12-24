// Feed meshlets selected by `pick.wesl` to Bevy's own material shaders. Output locations must
// match `VertexOutput` in Bevy's `prepass/io.wesl`.
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX};
import package::drawing::Row;
import package::meshlets::{facing, source, vec3_at, vertices};

@group(2) @binding(0) var<storage, read> table: array<Row>;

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
    var out: Corner;
    out.clip = NO_POSITION;
    let from_ = source(instance, corner);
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
    if dot(own, own) <= 1e-20 { own = facing(from_.meshlet, corner / 3u); }
    let along = vec4f(vec3_at(at + 8u), 0.) * m;

    out.clip = from_.own.clip_from_mesh * position;
    out.uv = vec2f(vertices[at + 3u], vertices[at + 4u]);
    out.normal = normalize(mirror * (sides * own));
    out.tangent = vec4f(along / max(length(along), 1e-30), vertices[at + 11u] * mirror);
    out.world = vec4f(position * m, 1.);
    out.before = vec4f(position * table[from_.place].previous, 1.);
    out.row = from_.place;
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
