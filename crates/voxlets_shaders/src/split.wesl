// Prepares vertices for simplification. Run `split` to separate positions from the values
// that should survive simplification. To find positions shared by several surfaces, put the
// positions of all of them in one list and run `join`. Then run `claim` for each surface,
// and `lock` for each.
struct Params {
    // Threads in one row of the dispatch.
    width: u32,
    // Vertices in this surface, or in all of them for `join`.
    count: u32,
    // Vertices in the surfaces before this one.
    first: u32,
    // This surface's place among the ones that may touch, and how many there are.
    surface: u32,
    surfaces: u32,
    // Places in the hash table.
    slots: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
// Twelve values each: position, texture position, normal, then tangent.
@group(0) @binding(1) var<storage, read> vertices: array<f32>;
@group(0) @binding(2) var<storage, read_write> positions: array<vec4f>;
// Five values each: normal, then texture position.
@group(0) @binding(3) var<storage, read_write> attributes: array<f32>;
// The same number for equal positions.
@group(0) @binding(4) var<storage, read> places: array<u32>;
// The last surface at each position, counting from one, then the first, counting back
// from the end.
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

// A hash table with one place for each different position. A place holds one more than the
// number of a vertex there, or zero while it is empty. Start with all zeros.
@group(0) @binding(7) var<storage, read_write> table: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> joined: array<u32>;
// The table is at most half full, so searches are short. This only stops a runaway.
@id(0) override MOST_STEPS: u32 = 65536u;
// What `join` writes when it gives up. `lock` then plays safe and locks the vertex.
const LOST: u32 = 0xffffffffu;

fn hash(position: vec3f) -> u32 {
    // Both zeros are the same position. Test the bits, because Metal may treat the zeros as
    // equal and leave them as they are.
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

// For each vertex, finds one vertex that speaks for everything at its position.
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
            // Another vertex may have taken it first, so look again.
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
    // The two add up to this only when the first and last are the same surface.
    locks[i] = select(FIXED, 0u, last + first == params.surfaces + 1u);
}
