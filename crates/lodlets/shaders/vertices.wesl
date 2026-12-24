// Turns a painted net into an ordinary indexed mesh with colours on its vertices. Faces that
// meet in a point share a vertex. Run `number`, read back how many vertices there are, then
// run `add_corners`, `finish` and `connect`. Each face must have 2 by 2 texels, one per corner.
import package::paint::{Evidence, evidence, faces, fit_coverage, in_range, matrix, mean_coverage, plane, planes};
import package::proxy_bake::g;
import package::proxy_common::{axis, index_of, lattice, tangents};
import package::paint::vertices as points;

// Each grid point holds zero if unused, one while claimed, then its vertex index plus two.
@group(0) @binding(34) var<storage, read_write> slots: array<atomic<u32>>;
// Eight words of the net's own report, then the number of vertices.
@group(0) @binding(35) var<storage, read_write> report: array<atomic<u32>>;
// Sums for each vertex, in the order of the constants below.
@group(0) @binding(36) var<storage, read_write> sums: array<atomic<i32>>;
@group(0) @binding(37) var<storage, read_write> positions: array<vec4f>;
@group(0) @binding(38) var<storage, read_write> values: array<f32>;
@group(0) @binding(39) var<storage, read_write> packed: array<u32>;
@group(0) @binding(40) var<storage, read> corners: array<u32>;
@group(0) @binding(41) var<storage, read_write> joined: array<u32>;

const COLOR: u32 = 0u;
const DIAGONAL: u32 = 3u;
const CROSS: u32 = 6u;
// Total visibility of the corners sharing this vertex.
const SEEN: u32 = 9u;
const MOMENTS: u32 = 10u;
const TURNED: u32 = 13u;
// Total weight of material samples at this vertex.
const MASS: u32 = 16u;
const POINT: u32 = 17u;
const WORDS: u32 = 18u;
const SCALE: f32 = 65536.;

const VALUES: u32 = 15u;
const PACKED: u32 = 7u;

// Map a face corner to its grid point.
fn point_at(corner: u32) -> u32 {
    let face = faces[corner / 4u];
    let across = tangents((face.w >> 1u) & 3u);
    let p = lattice(face) + (corner & 1u) * axis(across.x) + ((corner >> 1u) & 1u) * axis(across.y);
    return index_of(p, g.dims + 1u);
}

@compute @workgroup_size(64)
fn number(@builtin(global_invocation_id) id: vec3u) {
    if !in_range(id.x) { return; }
    let p = point_at(id.x);
    // The first thread to arrive numbers the point. Later ones must not change the number.
    if atomicMax(&slots[p], 1u) == 0u { atomicStore(&slots[p], atomicAdd(&report[8], 1u) + 2u); }
}

fn add(at: u32, value: f32) { atomicAdd(&sums[at], i32(round(value * SCALE))); }
fn add3(at: u32, value: vec3f) {
    add(at, value.x);
    add(at + 1u, value.y);
    add(at + 2u, value.z);
}

// Weight coverage by visibility. An unseen corner contributes no evidence of a gap.
@compute @workgroup_size(64)
fn add_corners(@builtin(global_invocation_id) id: vec3u) {
    plane = planes[0];
    if !in_range(id.x) { return; }
    let p = point_at(id.x);
    let at = WORDS * (atomicLoad(&slots[p]) - 2u);
    let own = evidence[id.x];
    let mean = mean_coverage(own);
    let coverage = fit_coverage(own, true, vec3f(mean.x));
    add3(at + COLOR, own.rgb);
    add3(at + DIAGONAL, mean.y * coverage.a);
    add3(at + CROSS, mean.y * coverage.off);
    add(at + SEEN, mean.y);
    add3(at + MOMENTS, own.diag);
    add3(at + TURNED, own.off);
    add(at + MASS, own.weight);
    atomicStore(&sums[at + POINT], i32(p));
}

fn sum(at: u32) -> f32 { return f32(atomicLoad(&sums[at])) / SCALE; }
fn sum3(at: u32) -> vec3f { return vec3f(sum(at), sum(at + 1u), sum(at + 2u)); }

// Transform the coverage or normal matrix from tile axes to world axes.
fn turn(diagonal: vec3f, cross_: vec3f) -> mat3x3f {
    let r = mat3x3f(g.world[0].xyz, g.world[1].xyz, g.world[2].xyz);
    return r * matrix(diagonal, cross_) * transpose(r);
}

@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&positions) { return; }
    let at = WORDS * id.x;
    // Apply the tile transform without its translation.
    let position = (g.world * vec4f(points[atomicLoad(&sums[at + POINT])].xyz, 0.)).xyz;
    let mass = sum(at + MASS);
    let seen = max(sum(at + SEEN), 1e-6);
    let color = sum3(at + COLOR) / max(mass, 1e-6);
    let coverage = turn(sum3(at + DIAGONAL) / seen, sum3(at + CROSS) / seen);
    var normals = mat3x3f(vec3f(1. / 3., 0., 0.), vec3f(0., 1. / 3., 0.), vec3f(0., 0., 1. / 3.));
    if mass > 0. { normals = turn(sum3(at + MOMENTS) / mass, sum3(at + TURNED) / mass); }

    var all = array<vec3f, 5>(
        color,
        vec3f(coverage[0].x, coverage[1].y, coverage[2].z), vec3f(coverage[1].z, coverage[2].x, coverage[0].y),
        vec3f(normals[0].x, normals[1].y, normals[2].z), vec3f(normals[1].z, normals[2].x, normals[0].y),
    );
    positions[id.x] = vec4f(position, 1.);
    for (var i = 0u; i < VALUES; i++) { values[VALUES * id.x + i] = all[i / 3u][i % 3u]; }
    // Weight RGB by average coverage along the three axes only in the unpacked values.
    let weight = dot(all[1], vec3f(1. / 3.));
    for (var i = 0u; i < 3u; i++) { values[VALUES * id.x + i] = weight * color[i]; }

    // The three moments on the diagonal add up to one, so two of them are enough.
    let out = PACKED * id.x;
    packed[out] = bitcast<u32>(position.x);
    packed[out + 1u] = bitcast<u32>(position.y);
    packed[out + 2u] = bitcast<u32>(position.z);
    packed[out + 3u] = pack4x8unorm(vec4f(all[0], all[1].x));
    packed[out + 4u] = pack4x8unorm(vec4f(all[1].yz, all[3].xy));
    packed[out + 5u] = pack4x8snorm(vec4f(all[2], 0.));
    packed[out + 6u] = pack4x8snorm(vec4f(2. * all[4], 0.));
}

@compute @workgroup_size(64)
fn connect(@builtin(global_invocation_id) id: vec3u) {
    if id.x < arrayLength(&joined) { joined[id.x] = atomicLoad(&slots[point_at(corners[id.x])]) - 2u; }
}
