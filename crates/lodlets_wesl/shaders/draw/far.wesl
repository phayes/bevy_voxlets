// Draw far meshes with a shader of your own. Call `far_corner` in the vertex shader and
// `far_surface` in the pixel shader. Each vertex stores colour and the fraction covered from
// different directions so gaps between leaves can still show through.
import pecania::meshlets::draw::{NO_POSITION, NO_VERTEX};
import package::layout::drawing::PAINTED;
import package::layout::fetch::{batch, source};
import package::layout::mesh_view::{objects, previous, relinquished, view};
import package::surface::{FAR_PAINT, Surface, matte, painted, screen};

// Ratio of represented surface area to the meshlet's own area.
@group(1) @binding(0) var<storage, read> areas: array<f32>;
// Seven words per vertex. Three floats give the position and four words pack colour,
// coverage and normal data into bytes.
@group(1) @binding(4) var<storage, read> packed: array<u32>;

public struct FarCorner {
    // The pixel's position and depth in the pixel shader.
    @builtin(position) @invariant clip: vec4f,
    @location(0) world: vec3f,
    @location(1) before: vec3f,
    // RGB multiplied by average coverage, with that coverage in w.
    @location(2) color: vec4f,
    // Coverage and the average of n * transpose(n) over normals n are symmetric matrices.
    // Each uses two vectors in the order (xx, yy, zz), (yz, zx, xy).
    @location(3) covered: vec3f,
    @location(4) covered_across: vec3f,
    @location(5) facing: vec3f,
    @location(6) facing_across: vec3f,
    @location(7) @interpolate(flat) tag: u32,
    // Vary the sample pattern between overlapping triangles.
    @location(8) @interpolate(flat) salt: u32,
}

public fn far_corner(instance: u32, index: u32) -> FarCorner {
    var out: FarCorner;
    out.clip = NO_POSITION;
    let from_ = source(instance, index);
    if from_.vertex == NO_VERTEX { return out; }
    let at = 7u * (from_.own.first_vertex + from_.vertex);
    let position = vec4f(bitcast<f32>(packed[at]), bitcast<f32>(packed[at + 1u]), bitcast<f32>(packed[at + 2u]), 1.);
    let object = objects[from_.own.object];
    out.clip = from_.own.clip_from_mesh * position;
    out.world = (object.world * position).xyz;
    out.before = (object.previous * position).xyz;

    let a = unpack4x8unorm(packed[at + 3u]);
    let b = unpack4x8unorm(packed[at + 4u]);
    // Weight colours by coverage so an empty corner cannot tint its neighbours.
    let weight = (a.w + b.x + b.y) / 3.;
    out.color = vec4f(weight * a.xyz, weight);
    // Increase coverage to compensate for area lost during simplification.
    // Values above one keep every sample.
    let area = areas[from_.meshlet];
    out.covered = area * vec3f(a.w, b.xy);
    out.covered_across = area * unpack4x8snorm(packed[at + 5u]).xyz;
    out.facing = vec3f(b.zw, 1. - b.z - b.w);
    out.facing_across = 0.5 * unpack4x8snorm(packed[at + 6u]).xyz;

    out.tag = from_.own.tag;
    // Use the first corner's position for the whole triangle. Instance indices can change
    // on rebuild. Include the group ID so identical meshes get different patterns.
    out.salt = mix(packed[at] ^ mix(packed[at + 1u] ^ mix(packed[at + 2u] ^ mix(from_.own.tag & 65534u))));
    return out;
}

// Hash an integer to get a repeatable sample pattern.
fn mix(key: u32) -> u32 {
    let state = key * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn unit(random: u32) -> f32 { return (f32(random >> 9u) + 0.5) / 8388608.; }

// Find the world direction back towards the viewer from two points on the pixel's ray.
// Subtract in camera space to keep precision in large worlds. This also works for parallel rays.
fn toward_camera(pixel: vec2f) -> vec3f {
    let xy = ((pixel - view.viewport.xy) / view.viewport.zw - 0.5) * vec2f(2., -2.);
    let near = view.unproject * vec4f(xy, 1., 1.);
    let far = view.unproject * vec4f(xy, 0.25, 1.);
    let back = near.xyz / near.w - far.xyz / far.w;
    return normalize((view.pose * vec4f(back, 0.)).xyz);
}

// Sample a surface normal visible from `eye`. The two random values select a direction
// from the distribution described by the diagonal (`facing`) and other entries (`across`).
//
// This follows Heitz et al., "The SGGX microflake distribution", 2015.
fn seen_normal(facing: vec3f, across: vec3f, eye: vec3f, random: vec2f) -> vec3f {
    // Add a small diagonal term to avoid division by zero for flat surfaces.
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

    // Stretch a sample on the viewer-facing hemisphere to fit the normal distribution.
    let r = sqrt(random.x);
    let turn = 6.2831853 * random.y;
    let first = vec3f(volume / slope, 0., 0.);
    let second = vec3f(-length_ * (ki * ji - kj * ii) / slope, length_ * slope, 0.);
    let third = vec3f(length_ * ki, length_ * ji, length_ * ii);
    let m = normalize(r * cos(turn) * first + r * sin(turn) * second + sqrt(max(1. - random.x, 0.)) * third);
    return normalize(m.x * k + m.y * j + m.z * eye);
}

// Discards the pixel if it shows a gap or if individual voxels draw it.
public fn far_surface(in: FarCorner) -> Surface {
    if relinquished(in.clip, in.tag, batch.phase) { discard; }

    let eye = toward_camera(in.clip.xy);
    let covered = dot(in.covered, eye * eye) + 2. * dot(in.covered_across, eye.yzx * eye.zxy);
    // Overlapping surfaces must discard pixels independently or their gaps will line up.
    let pixel = vec2u(in.clip.xy);
    let random = mix(mix(pixel.x + 65537u * pixel.y) ^ in.salt ^ (batch.phase * 0x9e3779b9u));
    if unit(random) >= covered { discard; }

    let n = seen_normal(in.facing, in.facing_across, eye, vec2f(unit(mix(random)), unit(mix(~random))));
    var color = max(in.color.xyz / max(in.color.w, 1e-5), vec3f());
    if (batch.flags & PAINTED) != 0u { color = painted(color, FAR_PAINT); }
    return matte(color, n);
}

// How far this point moved across the image since the last frame, as a fraction of its size.
public fn far_motion(in: FarCorner) -> vec2f {
    return screen(view.stable * vec4f(in.world, 1.)) - screen(previous.stable * vec4f(in.before, 1.));
}

// The two words supplied by the application in Formats.
public fn view_words(in: FarCorner) -> vec2u { return batch.words; }
