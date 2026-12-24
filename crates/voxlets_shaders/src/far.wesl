// Draws the meshlets of far meshes, which `pick.wesl` chose like all others. Their colours are
// on their vertices. So is how much of the surface is there from each side, because a far mesh
// stands for many small leaves with gaps between them.
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX};
import package::meshlets::{Output, batch, objects, previous, relinquished, source, view, visible};
import package::drawing::PAINTED;
import package::surface::{FAR_PAINT, gbuffer, painted, screen};

// How many times its own area each meshlet stands for.
@group(1) @binding(0) var<storage, read> areas: array<f32>;
// Seven words each: the position, then colours, coverage and normals as bytes.
@group(1) @binding(4) var<storage, read> packed: array<u32>;

struct Corner {
    @builtin(position) @invariant clip: vec4f,
    @location(0) world: vec3f,
    @location(1) before: vec3f,
    // Multiplied by the last number.
    @location(2) color: vec4f,
    // Two symmetric matrices: how much is covered, and the average of every normal times
    // itself. The first three values are on the diagonal, the others are yz, zx and xy.
    @location(3) covered: vec3f,
    @location(4) covered_across: vec3f,
    @location(5) facing: vec3f,
    @location(6) facing_across: vec3f,
    @location(7) @interpolate(flat) tag: u32,
    // Different for triangles that are behind each other.
    @location(8) @interpolate(flat) salt: u32,
}

@vertex
fn far_corner(@builtin(instance_index) instance: u32, @builtin(vertex_index) corner: u32) -> Corner {
    var out: Corner;
    out.clip = NO_POSITION;
    let from_ = source(instance, corner);
    if from_.vertex == NO_VERTEX { return out; }
    let at = 7u * (from_.own.first_vertex + from_.vertex);
    let position = vec4f(bitcast<f32>(packed[at]), bitcast<f32>(packed[at + 1u]), bitcast<f32>(packed[at + 2u]), 1.);
    let object = objects[from_.own.object];
    out.clip = from_.own.clip_from_mesh * position;
    out.world = (object.world * position).xyz;
    out.before = (object.previous * position).xyz;

    let a = unpack4x8unorm(packed[at + 3u]);
    let b = unpack4x8unorm(packed[at + 4u]);
    // Corners that cover more count for more. Nothing is known about the colour of a corner that
    // covers nothing.
    let weight = (a.w + b.x + b.y) / 3.;
    out.color = vec4f(weight * a.xyz, weight);
    // Simpler triangles have less area, so they cover more of it. This can go above one, which
    // then covers everything.
    let area = areas[visible[batch.first_visible + instance].y];
    out.covered = area * vec3f(a.w, b.xy);
    out.covered_across = area * unpack4x8snorm(packed[at + 5u]).xyz;
    out.facing = vec3f(b.zw, 1. - b.z - b.w);
    out.facing_across = 0.5 * unpack4x8snorm(packed[at + 6u]).xyz;

    out.tag = from_.own.tag;
    // The whole triangle uses its first corner's value. Numbers such as `instance` can differ
    // when a mesh is made again, which would change the pattern.
    // Its group's own number keeps two meshes with the same shape apart.
    out.salt = mix(packed[at] ^ mix(packed[at + 1u] ^ mix(packed[at + 2u] ^ mix(from_.own.tag & 65534u))));
    return out;
}

// Turns any number into one that looks random.
fn mix(key: u32) -> u32 {
    let state = key * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn unit(random: u32) -> f32 { return (f32(random >> 9u) + 0.5) / 8388608.; }

// The direction from a pixel back to the camera, in the world. Rays are parallel in some views,
// so this doesn't start from the camera's position. It is worked out relative to the camera,
// because positions in a large world are too coarse to subtract.
fn toward_camera(pixel: vec2f) -> vec3f {
    let xy = ((pixel - view.viewport.xy) / view.viewport.zw - 0.5) * vec2f(2., -2.);
    let near = view.unproject * vec4f(xy, 1., 1.);
    let far = view.unproject * vec4f(xy, 0.25, 1.);
    let back = near.xyz / near.w - far.xyz / far.w;
    return normalize((view.pose * vec4f(back, 0.)).xyz);
}

// Picks one of the normals that show from the direction `eye`, using two random numbers.
// `facing` and `across` are the average of every normal times itself.
//
// This follows Heitz et al., "The SGGX microflake distribution", 2015.
fn seen_normal(facing: vec3f, across: vec3f, eye: vec3f, random: vec2f) -> vec3f {
    // Keep a little of every direction, so that nothing below divides by zero.
    let s = mat3x3f(
        vec3f(facing.x + 1e-4, across.z, across.y),
        vec3f(across.z, facing.y + 1e-4, across.x),
        vec3f(across.y, across.x, facing.z + 1e-4),
    );

    // Two directions at right angles to the eye and to each other.
    let side = select(-1., 1., eye.z >= 0.);
    let a = -1. / (side + eye.z);
    let b = eye.x * eye.y * a;
    let k = vec3f(1. + side * eye.x * eye.x * a, side * b, -side * eye.x);
    let j = vec3f(b, side + eye.y * eye.y * a, -eye.y);

    let sk = s * k;
    let sj = s * j;
    let si = s * eye;
    let kk = dot(k, sk);
    let jj = dot(j, sj);
    let ii = max(dot(eye, si), 1e-9);
    let kj = dot(k, sj);
    let ki = dot(k, si);
    let ji = dot(j, si);
    let volume = sqrt(max(kk * jj * ii - kj * kj * ii - ki * ki * jj - ji * ji * kk + 2. * kj * ki * ji, 0.));
    let length_ = 1. / sqrt(ii);
    let slope = sqrt(max(jj * ii - ji * ji, 1e-12));

    // A random point on the half of a ball that faces the eye, stretched to fit.
    let r = sqrt(random.x);
    let turn = 6.2831853 * random.y;
    let first = vec3f(volume / slope, 0., 0.);
    let second = vec3f(-length_ * (ki * ji - kj * ii) / slope, length_ * slope, 0.);
    let third = vec3f(length_ * ki, length_ * ji, length_ * ii);
    let m = normalize(r * cos(turn) * first + r * sin(turn) * second + sqrt(max(1. - random.x, 0.)) * third);
    return normalize(m.x * k + m.y * j + m.z * eye);
}

@fragment
fn far(in: Corner) -> Output {
    if relinquished(in.clip, in.tag, batch.phase) { discard; }

    let eye = toward_camera(in.clip.xy);
    let covered = dot(in.covered, eye * eye) + 2. * dot(in.covered_across, eye.yzx * eye.zxy);
    // Surfaces behind each other must not leave out the same pixels.
    let pixel = vec2u(in.clip.xy);
    let random = mix(mix(pixel.x + 65537u * pixel.y) ^ in.salt ^ (batch.phase * 0x9e3779b9u));
    if unit(random) >= covered { discard; }

    let n = seen_normal(in.facing, in.facing_across, eye, vec2f(unit(mix(random)), unit(mix(~random))));
    let motion = screen(view.stable * vec4f(in.world, 1.)) - screen(previous.stable * vec4f(in.before, 1.));
    var color = max(in.color.xyz / max(in.color.w, 1e-5), vec3f());
    if (batch.flags & PAINTED) != 0u { color = painted(color, FAR_PAINT); }
    return Output(gbuffer(color, n, batch.surface), 1u, vec4f(n * 0.5 + 0.5, 1.), motion);
}
