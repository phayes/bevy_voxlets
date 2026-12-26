// Count each meshlet once if decoding failed or any vertex or triangle index is out of range.
struct Params {
    // Total threads across one row of workgroups.
    width: u32,
    meshlets: u32,
    // Vertex count for the entire mesh, shared by all its meshlets.
    vertices: u32,
}
struct Meshlet {
    first_vertex: u32,
    vertex_count: u32,
    first_triangle: u32,
    triangle_count: u32,
    group: u32,
    source: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> meshlets: array<Meshlet>;
@group(0) @binding(2) var<storage, read> vertices: array<u32>;
@group(0) @binding(3) var<storage, read> triangles: array<u32>;
@group(0) @binding(4) var<storage, read> statuses: array<u32>;
@group(0) @binding(5) var<storage, read_write> damaged: array<atomic<u32>>;

const DECODED: u32 = 1u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let i = id.y * params.width + id.x;
    if i >= params.meshlets { return; }
    let m = meshlets[i];
    var good = statuses[i] == DECODED;
    for (var k = 0u; k < min(m.vertex_count, 256u); k++) {
        good &= vertices[m.first_vertex + k] < params.vertices;
    }
    for (var k = 0u; k < min(m.triangle_count, 256u); k++) {
        let corners = triangles[m.first_triangle + k];
        let a = corners & 0xffu;
        let b = (corners >> 8u) & 0xffu;
        let c = (corners >> 16u) & 0xffu;
        good &= max(a, max(b, c)) < m.vertex_count;
    }
    if !good { atomicAdd(&damaged[0], 1u); }
}
