// Turns generated triangles into checked surfaces, one per material. Run `inspect`
// first and read its report. Then run `keys` if the mesh has several materials, and
// sort the triangles by key. For each surface, run `claim`, `find`, `keep` and `number`
// to join equal vertices. Read the vertex count from the report, then run `emit_indices`
// and `emit_vertices`.
struct Params {
    vertices: u32,
    // The most triangles the buffers can hold.
    capacity: u32,
    // Counted items per triangle. Zero means `capacity` is the exact count.
    unit: u32,
    materials: u32,
    // The material of every triangle, unless PER_TRIANGLE is set.
    material: u32,
    flags: u32,
    // Threads in one row of the dispatch.
    width: u32,
    // The first triangle in this surface.
    first: u32,
    // Threads with work to do. See each entry point for what they work on.
    count: u32,
    // Places in the hash table.
    places: u32,
}
const INDEXED: u32 = 1u;
const PER_TRIANGLE: u32 = 2u;
const SORTED: u32 = 4u;
const KEEP_UV: u32 = 8u;
const KEEP_TANGENT: u32 = 16u;

// Position and U, then V and normal, then tangent, as raw bits.
struct Vertex { a: vec4u, b: vec4u, c: vec4u }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<u32>;
@group(0) @binding(4) var<storage, read> counter: array<u32>;

// Problems found, as flags, then a count and the first bad triangle. The count is of
// triangles after `inspect` and of joined vertices after `number`. From `inspect`, each
// material then has a triangle count and the lower and upper corners of its bounds.
@group(0) @binding(5) var<storage, read_write> report: array<atomic<u32>>;
const OVERFLOW: u32 = 1u;
const INCOMPLETE: u32 = 2u;
const BAD_MATERIAL: u32 = 4u;
const BAD_INDEX: u32 = 8u;
const NOT_FINITE: u32 = 16u;
const CROWDED: u32 = 32u;
const HEADER: u32 = 3u;
const STRIDE: u32 = 7u;

fn item(id: vec3u) -> u32 { return id.y * params.width + id.x; }
fn fail(flag: u32, triangle: u32) {
    atomicOr(&report[0], flag);
    atomicMin(&report[2], triangle);
}

fn corner(triangle: u32, k: u32) -> u32 {
    let at = 3u * triangle + k;
    if (params.flags & INDEXED) != 0u { return indices[at]; }
    return at;
}
fn material(triangle: u32) -> u32 {
    if (params.flags & PER_TRIANGLE) != 0u { return materials[triangle]; }
    return params.material;
}

fn finite(v: vec4u) -> bool { return all((v & vec4u(0x7f800000u)) != vec4u(0x7f800000u)); }
// Both zeros count as the same position.
fn zeros(v: vec4u) -> vec4u { return select(v, vec4u(0u), v == vec4u(0x80000000u)); }
// Maps the bits of a float to an integer with the same order.
fn ordered(v: vec3u) -> vec3u {
    return select(v ^ vec3u(0x80000000u), ~v, v >= vec3u(0x80000000u));
}

@compute @workgroup_size(64)
fn inspect(@builtin(global_invocation_id) id: vec3u) {
    var live = params.capacity;
    if params.unit != 0u {
        let counted = counter[0];
        live = counted / params.unit;
        if counted % params.unit != 0u { atomicOr(&report[0], INCOMPLETE); }
        if live > params.capacity { atomicOr(&report[0], OVERFLOW); }
    }
    let triangle = item(id);
    if triangle == 0u { atomicStore(&report[1], live); }
    if triangle >= min(live, params.capacity) { return; }

    let owner = material(triangle);
    if owner >= params.materials {
        fail(BAD_MATERIAL, triangle);
        return;
    }
    var low = vec3u(0xffffffffu);
    var high = vec3u(0u);
    for (var k = 0u; k < 3u; k++) {
        let at = corner(triangle, k);
        if at >= params.vertices {
            fail(BAD_INDEX, triangle);
            return;
        }
        let v = vertices[at];
        if !finite(vec4u(v.a.xyz, 0u)) || !finite(vec4u(v.b.yzw, 0u)) {
            fail(NOT_FINITE, triangle);
            return;
        }
        let place = ordered(zeros(v.a).xyz);
        low = min(low, place);
        high = max(high, place);
    }
    let base = HEADER + STRIDE * owner;
    atomicAdd(&report[base], 1u);
    for (var axis = 0u; axis < 3u; axis++) {
        atomicMin(&report[base + 1u + axis], low[axis]);
        atomicMax(&report[base + 4u + axis], high[axis]);
    }
}

@group(0) @binding(6) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(64)
fn keys(@builtin(global_invocation_id) id: vec3u) {
    let triangle = item(id);
    if triangle < params.count { output[triangle] = material(triangle); }
}

// Triangle numbers sorted by material.
@group(0) @binding(7) var<storage, read> order: array<u32>;

fn triangle_at(at: u32) -> u32 {
    if (params.flags & SORTED) != 0u { return order[params.first + at]; }
    return params.first + at;
}
// Reads one corner, clearing whatever its material doesn't use.
fn clean(at: u32) -> Vertex {
    var v = vertices[corner(triangle_at(at / 3u), at % 3u)];
    if (params.flags & KEEP_UV) == 0u {
        v.a.w = 0u;
        v.b.x = 0u;
    }
    if (params.flags & KEEP_TANGENT) == 0u { v.c = vec4u(0u); }
    return Vertex(zeros(v.a), zeros(v.b), zeros(v.c));
}

fn stir(h: u32, word: u32) -> u32 {
    var k = word * 0xcc9e2d51u;
    k = ((k << 15u) | (k >> 17u)) * 0x1b873593u;
    let mixed = h ^ k;
    return ((mixed << 13u) | (mixed >> 19u)) * 5u + 0xe6546b64u;
}
fn hash(v: Vertex) -> u32 {
    var h = 0x9e3779b9u;
    for (var i = 0u; i < 4u; i++) {
        h = stir(h, v.a[i]);
        h = stir(h, v.b[i]);
        h = stir(h, v.c[i]);
    }
    h = (h ^ (h >> 16u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    return h ^ (h >> 16u);
}
fn same(a: Vertex, b: Vertex) -> bool {
    return all(a.a == b.a) && all(a.b == b.b) && all(a.c == b.c);
}

// A hash table with one place for each different vertex. A place holds one more than
// the first matching corner, or zero while it is empty. Start with all zeros.
@group(0) @binding(8) var<storage, read_write> table: array<atomic<u32>>;
// The table is at most half full, so searches are short. This only stops a runaway.
const MOST_STEPS: u32 = 4096u;

// For each corner, finds the place that belongs to its vertex and offers itself.
@compute @workgroup_size(64)
fn claim(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.count { return; }
    let own = clean(at);
    if !finite(vec4u(own.a.w, own.b.x, 0u, 0u)) || !finite(own.c) {
        fail(NOT_FINITE, triangle_at(at / 3u));
        return;
    }
    var place = hash(own) % params.places;
    for (var i = 0u; i < MOST_STEPS; i++) {
        let found = atomicLoad(&table[place]);
        if found == 0u {
            if atomicCompareExchangeWeak(&table[place], 0u, at + 1u).exchanged { return; }
            // Another corner may have taken it first, so look again.
            continue;
        }
        if same(own, clean(found - 1u)) {
            atomicMin(&table[place], at + 1u);
            return;
        }
        place = (place + 1u) % params.places;
    }
    fail(CROWDED, triangle_at(at / 3u));
}

// The first corner with the same vertex as each corner.
@group(0) @binding(9) var<storage, read_write> firsts: array<u32>;

// For each corner, looks up the first one that matches it.
@compute @workgroup_size(64)
fn find(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.count { return; }
    firsts[at] = at;
    let own = clean(at);
    var place = hash(own) % params.places;
    for (var i = 0u; i < MOST_STEPS; i++) {
        let found = atomicLoad(&table[place]);
        // Only a corner that `claim` reported has no place.
        if found == 0u { return; }
        if same(own, clean(found - 1u)) {
            firsts[at] = found - 1u;
            return;
        }
        place = (place + 1u) % params.places;
    }
}

// Which of 32 corners come first, as bits, then how many come first in the words
// before this one in its block. A block has 64 words.
struct Kept { bits: u32, before: u32 }
@group(0) @binding(10) var<storage, read_write> kept: array<Kept>;
// How many corners come first in each block. After `number`, how many do before it.
@group(0) @binding(12) var<storage, read_write> blocks: array<u32>;
var<workgroup> counts: array<u32, 64>;

// For each word of 32 corners, marks those that come first. `count` is of corners.
@compute @workgroup_size(64)
fn keep(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let word = item(id);
    var bits = 0u;
    for (var k = 0u; k < 32u; k++) {
        let at = 32u * word + k;
        if at < params.count && firsts[at] == at { bits |= 1u << k; }
    }
    counts[lane] = countOneBits(bits);
    workgroupBarrier();
    var before = 0u;
    for (var k = 0u; k < lane; k++) { before += counts[k]; }
    if 32u * word < params.count { kept[word] = Kept(bits, before); }
    if lane == 63u && 32u * (word - lane) < params.count {
        blocks[word / 64u] = before + counts[lane];
    }
}

var<workgroup> sums: array<u32, 256>;

// Turns block counts into starting positions, in one workgroup. `count` is of blocks.
@compute @workgroup_size(256)
fn number(@builtin(local_invocation_index) lane: u32) {
    let share = (params.count + 255u) / 256u;
    let first = min(params.count, lane * share);
    let end = min(params.count, first + share);
    var total = 0u;
    for (var i = first; i < end; i++) { total += blocks[i]; }
    sums[lane] = total;
    workgroupBarrier();
    if lane == 0u {
        var running = 0u;
        for (var i = 0u; i < 256u; i++) {
            let own = sums[i];
            sums[i] = running;
            running += own;
        }
        atomicStore(&report[1], running);
    }
    workgroupBarrier();
    var running = sums[lane];
    for (var i = first; i < end; i++) {
        let own = blocks[i];
        blocks[i] = running;
        running += own;
    }
}

// The joined vertex that a first corner became. They keep the order of their corners.
fn vertex_of(first: u32) -> u32 {
    let word = kept[first / 32u];
    let below = word.bits & ((1u << (first % 32u)) - 1u);
    return blocks[first / 2048u] + word.before + countOneBits(below);
}

// For each triangle, writes its three joined vertices.
@compute @workgroup_size(64)
fn emit_indices(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.count { return; }
    for (var k = 0u; k < 3u; k++) {
        output[3u * at + k] = vertex_of(firsts[3u * at + k]);
    }
}

@group(0) @binding(11) var<storage, read_write> output_vertices: array<Vertex>;

// For each corner, writes its vertex if it comes first.
@compute @workgroup_size(64)
fn emit_vertices(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at < params.count && firsts[at] == at { output_vertices[vertex_of(at)] = clean(at); }
}
