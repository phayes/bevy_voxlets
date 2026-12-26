// Build one surface per material from generated triangles. Run `inspect` first and check
// its report. For multiple materials, run `keys` and sort the triangles by material key.
// On each surface run `claim`, `find`, `keep` and `number` in order to merge identical
// vertices. Read the resulting vertex count before running `emit_indices` and `emit_vertices`.
import lodlets::layout::sum::running_sum;

struct Params {
    vertices: u32,
    // Triangle capacity of the input buffers.
    capacity: u32,
    // Counter units per triangle. Zero uses `capacity` as the exact triangle count.
    unit: u32,
    materials: u32,
    // Shared material index unless PER_TRIANGLE is set.
    material: u32,
    flags: u32,
    // Threads in one row of the dispatch.
    width: u32,
    // The first triangle in this surface.
    first: u32,
    // Input count for this pass, in triangles, corners or blocks.
    count: u32,
    // Number of hash table slots.
    places: u32,
}
const INDEXED: u32 = 1u;
const PER_TRIANGLE: u32 = 2u;
const SORTED: u32 = 4u;
const KEEP_UV: u32 = 8u;
const KEEP_TANGENT: u32 = 16u;
const COLORED: u32 = 32u;

// Raw float bits in three groups of four. Position and U come first, then V and normal,
// then the tangent and its sign.
struct Vertex { a: vec4u, b: vec4u, c: vec4u }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> materials: array<u32>;
@group(0) @binding(4) var<storage, read> counter: array<u32>;
// With COLORED set, each vertex has three f32 bit patterns in RGB order.
@group(0) @binding(13) var<storage, read> colors: array<u32>;

// The report starts with error flags, a count and the first invalid triangle index.
// `inspect` counts triangles and appends each material's triangle count and bounds.
// `number` replaces the header count with the number of distinct vertices.
@group(0) @binding(5) var<storage, read_write> report: array<atomic<u32>>;
const OVERFLOW: u32 = 1u;
const INCOMPLETE: u32 = 2u;
const BAD_MATERIAL: u32 = 4u;
const BAD_INDEX: u32 = 8u;
const NOT_FINITE: u32 = 16u;
const CROWDED: u32 = 32u;
const BAD_COLOR: u32 = 64u;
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
// Give positive and negative zero the same bits before comparing or hashing vertices.
fn zeros(v: vec4u) -> vec4u { return select(v, vec4u(0u), v == vec4u(0x80000000u)); }
// Preserve float order so integer minimum and maximum give the correct bounds.
fn ordered(v: vec3u) -> vec3u {
    return select(v ^ vec3u(0x80000000u), ~v, v >= vec3u(0x80000000u));
}

// As unsigned bits, negative values and NaNs exceed the bit pattern for 65408.
const MAX_COLOR: u32 = 0x477f8000u;
// Return the RGB bit patterns, or three zeros if the mesh has no vertex colours.
fn vertex_color(vertex: u32) -> vec3u {
    if (params.flags & COLORED) == 0u { return vec3u(0u); }
    let at = 3u * vertex;
    return zeros(vec4u(colors[at], colors[at + 1u], colors[at + 2u], 0u)).xyz;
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
        if any(vertex_color(at) > vec3u(MAX_COLOR)) {
            fail(BAD_COLOR, triangle);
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

// Original triangle indices in material order.
@group(0) @binding(7) var<storage, read> order: array<u32>;

fn triangle_at(at: u32) -> u32 {
    if (params.flags & SORTED) != 0u { return order[params.first + at]; }
    return params.first + at;
}
fn vertex_at(at: u32) -> u32 { return corner(triangle_at(at / 3u), at % 3u); }
// Clear unused attributes so they cannot prevent identical corners from merging.
fn clean(at: u32) -> Vertex {
    var v = vertices[vertex_at(at)];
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
fn hash(v: Vertex, color: vec3u) -> u32 {
    var h = 0x9e3779b9u;
    for (var i = 0u; i < 4u; i++) {
        h = stir(h, v.a[i]);
        h = stir(h, v.b[i]);
        h = stir(h, v.c[i]);
    }
    if (params.flags & COLORED) != 0u {
        for (var i = 0u; i < 3u; i++) { h = stir(h, color[i]); }
    }
    h = (h ^ (h >> 16u)) * 0x85ebca6bu;
    h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
    return h ^ (h >> 16u);
}
// Does this corner match both the vertex data and the colour exactly?
fn same(a: Vertex, color: vec3u, at: u32) -> bool {
    let b = clean(at);
    return all(a.a == b.a) && all(a.b == b.b) && all(a.c == b.c)
        && all(color == vertex_color(vertex_at(at)));
}

// Start with every slot zeroed. Each distinct vertex stores its first corner index
// plus one so zero always means empty.
@group(0) @binding(8) var<storage, read_write> table: array<atomic<u32>>;
// Bound the search even if many vertices collide in the half-full table.
const MOST_STEPS: u32 = 4096u;

// Record the lowest corner index for each distinct vertex.
@compute @workgroup_size(64)
fn claim(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.count { return; }
    let own = clean(at);
    if !finite(vec4u(own.a.w, own.b.x, 0u, 0u)) || !finite(own.c) {
        fail(NOT_FINITE, triangle_at(at / 3u));
        return;
    }
    let color = vertex_color(vertex_at(at));
    var place = hash(own, color) % params.places;
    for (var i = 0u; i < MOST_STEPS; i++) {
        let found = atomicLoad(&table[place]);
        if found == 0u {
            if atomicCompareExchangeWeak(&table[place], 0u, at + 1u).exchanged { return; }
            // Retry this slot in case another corner just claimed it.
            continue;
        }
        if same(own, color, found - 1u) {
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
    let color = vertex_color(vertex_at(at));
    var place = hash(own, color) % params.places;
    for (var i = 0u; i < MOST_STEPS; i++) {
        let found = atomicLoad(&table[place]);
        // A missing entry means `claim` already reported an error.
        if found == 0u { return; }
        if same(own, color, found - 1u) {
            firsts[at] = found - 1u;
            return;
        }
        place = (place + 1u) % params.places;
    }
}

// Each bit marks the first occurrence of a vertex among 32 corners. `before` counts
// set bits in earlier words of the same 64-word block.
struct Kept { bits: u32, before: u32 }
@group(0) @binding(10) var<storage, read_write> kept: array<Kept>;
// Vertex count per block. After `number`, each entry holds the block's first vertex index.
@group(0) @binding(12) var<storage, read_write> blocks: array<u32>;
var<workgroup> counts: array<u32, 64>;

// Mark first occurrences in groups of 32. Pass the total corner count in `count`.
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

// Run one workgroup with `count` set to the block count to compute vertex offsets.
@compute @workgroup_size(256)
fn number(@builtin(local_invocation_index) lane: u32) {
    let total = running_sum(&blocks, params.count, 1u, 0u, lane);
    if lane == 0u { atomicStore(&report[1], total); }
}

// Number distinct vertices in order of their first occurrence.
fn vertex_of(first: u32) -> u32 {
    let word = kept[first / 32u];
    let below = word.bits & ((1u << (first % 32u)) - 1u);
    return blocks[first / 2048u] + word.before + countOneBits(below);
}

// Write three indices per triangle into the merged vertex list.
@compute @workgroup_size(64)
fn emit_indices(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.count { return; }
    for (var k = 0u; k < 3u; k++) {
        output[3u * at + k] = vertex_of(firsts[3u * at + k]);
    }
}

@group(0) @binding(11) var<storage, read_write> output_vertices: array<Vertex>;

// Only the first corner using a vertex writes its attributes.
@compute @workgroup_size(64)
fn emit_vertices(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at < params.count && firsts[at] == at { output_vertices[vertex_of(at)] = clean(at); }
}

// Write three colour channels per vertex, in the same order as `emit_vertices`.
@compute @workgroup_size(64)
fn emit_colors(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.count || firsts[at] != at { return; }
    let color = vertex_color(vertex_at(at));
    let base = 3u * vertex_of(at);
    for (var i = 0u; i < 3u; i++) { output[base + i] = color[i]; }
}
