// Keep shared edges together during simplification. Run `split` to separate positions
// from normals and texture coordinates. Combine all positions into one list and run `join`.
// Run `claim` for every surface before running `lock` for any surface. After simplification,
// `grow` adds the vertices of leaves that were made larger.
struct Params {
    // Threads in one row of the dispatch.
    width: u32,
    // Vertices in this surface, in all of them for `join`, or to add for `grow`.
    count: u32,
    // Vertex offset of this surface in the combined list, or number of original vertices
    // for `grow`.
    first: u32,
    // Zero-based surface index and total number of surfaces that may touch.
    surface: u32,
    surfaces: u32,
    // Number of hash table slots.
    slots: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Twelve floats per vertex in position, UV, normal and tangent order.
@group(0) @binding(1) var<storage, read> vertices: array<f32>;
@group(0) @binding(2) var<storage, read_write> positions: array<vec4f>;
// Three normal components followed by two texture coordinates per vertex.
@group(0) @binding(3) var<storage, read_write> attributes: array<f32>;
// Vertices at the same position share an index.
@group(0) @binding(4) var<storage, read> places: array<u32>;
// Store the last surface counted from the start and the first counted from the end.
// Both counts start at one.
@group(0) @binding(5) var<storage, read_write> owners: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> locks: array<u32>;

const FIXED: u32 = 1u;

@compute @workgroup_size(64)
fn split(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * params.width + id.x;
    if i >= params.count { return; }
    let v = 12u * i;
    positions[i] = vec4f(vertices[v], vertices[v + 1u], vertices[v + 2u], 0.);
    for (var k = 0u; k < 3u; k++) { attributes[5u * i + k] = vertices[v + 5u + k]; }
    for (var k = 0u; k < 2u; k++) { attributes[5u * i + 3u + k] = vertices[v + 3u + k]; }
}

// Start with all slots zeroed. Each distinct position stores a vertex index plus one,
// leaving zero for empty slots.
@group(0) @binding(7) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> joined: array<u32>;
// Limit retries even if many positions collide in the half-full table.
@id(0) override MOST_STEPS: u32 = 65536u;
// If `join` exhausts its retries, `lock` must keep this vertex fixed.
const LOST: u32 = 0xffffffffu;

fn hash(position: vec3f) -> u32 {
    // Hash both signs of zero alike. Compare bits because Metal may treat the floats
    // as equal and skip the sign change.
    let bits = bitcast<vec3u>(position);
    let p = select(bits, vec3u(0u), bits == vec3u(0x80000000u));
    var h = 0x9e3779b9u;
    for (var k = 0u; k < 3u; k++) {
        h = (h ^ p[k]) * 0x85ebca6bu;
        h = (h ^ (h >> 13u)) * 0xc2b2ae35u;
        h ^= h >> 16u;
    }
    return h;
}

// Choose one representative vertex for each distinct position.
@compute @workgroup_size(64)
fn join(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * params.width + id.x;
    if i >= params.count { return; }
    let own = positions[i].xyz;
    joined[i] = LOST;
    var slot = hash(own) % params.slots;
    for (var k = 0u; k < MOST_STEPS; k++) {
        let found = atomicLoad(&table[slot]);
        if found == 0u {
            if atomicCompareExchangeWeak(&table[slot], 0u, i + 1u).exchanged {
                joined[i] = i;
                return;
            }
            // Retry this slot in case another vertex just claimed it.
            continue;
        }
        if all(positions[found - 1u].xyz == own) {
            joined[i] = found - 1u;
            return;
        }
        slot = (slot + 1u) % params.slots;
    }
}

@compute @workgroup_size(64)
fn claim(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * params.width + id.x;
    if i >= params.count { return; }
    let place = places[params.first + i];
    if place == LOST { return; }
    atomicMax(&owners[2u * place], params.surface + 1u);
    atomicMax(&owners[2u * place + 1u], params.surfaces - params.surface);
}

@compute @workgroup_size(64)
fn lock(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * params.width + id.x;
    if i >= params.count { return; }
    let place = places[params.first + i];
    if place == LOST {
        locks[i] = FIXED;
        return;
    }
    let last =atomicLoad(&owners[2u * place]);
    let first = atomicLoad(&owners[2u * place + 1u]);
    // Only a position owned by one surface has complementary counts and can move freely.
    locks[i] = select(FIXED, 0u, last + first == params.surfaces + 1u);
}

// New positions, each with the vertex that keeps its other values.
struct Grown { position: vec3f, vertex: u32 }
@group(0) @binding(9) var<storage, read> grown: array<Grown>;
@group(0) @binding(10) var<storage, read_write> extended: array<f32>;

// Add a vertex for each new position. `extended` must start with the `first` original ones.
@compute @workgroup_size(64)
fn grow(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * params.width + id.x;
    if i >= params.count { return; }
    let original = 12u * grown[i].vertex;
    let own = 12u * (params.first + i);
    for (var k = 0u; k < 3u; k++) { extended[own + k] = grown[i].position[k]; }
    for (var k = 3u; k < 12u; k++) { extended[own + k] = extended[original + k]; }
}
