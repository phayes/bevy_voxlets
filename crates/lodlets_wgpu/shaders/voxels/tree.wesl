// Build one search tree for each mesh's triangles and one for all mesh placements.
// Each tree uses the same index range for its items and nodes.
//
// Run `number_faces` and `boxes` once, then sort the items by tree and by key. Run
// `arrange` and `link` once each, then `fit` for levels 0 through 63 in order.
import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::spatial::bvh::{Bvh, BvhNode, bvh_view};
import nibe_gpu::spatial::bvh_build::{BvhBranch, BvhItem, bvh_build_plan, bvh_item, bvh_refit};

struct Params {
    items: u32,
    // The first items are triangles and the rest are placements.
    triangles: u32,
    ranges: u32,
    // The tree level for `fit`.
    level: u32,
    // Threads in one row of the dispatch.
    width: u32,
}
// Bounds, first item and count for one tree. Mesh trees also store the first vertex
// index and the surface ID.
struct Range { low: vec3f, first: u32, high: vec3f, count: u32, vertex: u32, surface: u32 }
struct Vertex { p: vec3f, u: f32, v_n: vec4f, t: vec4f }

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> faces: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> output_items: array<BvhItem>;
// All tree indices followed by all spatial sort keys, both in item order.
@group(0) @binding(4) var<storage, read_write> output_keys: array<u32>;
@group(0) @binding(14) var<storage, read> ranges: array<Range>;

fn item(id: vec3u) -> u32 { return id.y * params.width + id.x; }

// Find the tree containing this item. Ranges must be nonempty and sorted by first item.
fn owner_of(at: u32) -> u32 {
    var low = 0u;
    var high = params.ranges;
    while high - low > 1u {
        let middle = (low + high) / 2u;
        if ranges[middle].first <= at { low = middle; } else { high = middle; }
    }
    return low;
}

// Triangle indices relative to the mesh's first vertex.
@group(0) @binding(17) var<storage, read> indices: array<u32>;
@group(0) @binding(18) var<storage, read_write> output_faces: array<vec4u>;

// Write three indices into the shared vertex list followed by the surface ID.
@compute @workgroup_size(64)
fn number_faces(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.triangles { return; }
    let range = ranges[owner_of(at)];
    let corners = vec3u(indices[3u * at], indices[3u * at + 1u], indices[3u * at + 2u]);
    output_faces[at] = vec4u(corners + range.vertex, range.surface);
}

// Compute triangle bounds and assign sort keys that group nearby items.
// Placement bounds must already be in `output_items`.
@compute @workgroup_size(64)
fn boxes(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.items { return; }
    let owner = owner_of(at);
    let range = ranges[owner];
    var bounds: Box_3d_f32;
    var name = at;
    if at < params.triangles {
        let face = faces[at];
        let a = vertices[face.x].p;
        let b = vertices[face.y].p;
        let c = vertices[face.z].p;
        bounds = Box_3d_f32(min(min(a, b), c), max(max(a, b), c));
    } else {
        bounds = Box_3d_f32(output_items[at].low, output_items[at].high);
        name = at - params.triangles;
    }
    let result = bvh_item(bounds, name, Box_3d_f32(range.low, range.high));
    output_items[at] = result;
    output_keys[at] = owner;
    output_keys[params.items + at] = result.key;
}

// Copy items into sorted order.
@group(0) @binding(7) var<storage, read> order: array<u32>;
@group(0) @binding(10) var<storage, read> items: array<BvhItem>;
@compute @workgroup_size(64)
fn arrange(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at < params.items { output_items[at] = items[order[at]]; }
}

// Sorting must keep items within their tree's range so the original owner indices stay valid.
@group(0) @binding(16) var<storage, read> owners: array<u32>;
fn tree_of(at: u32) -> Bvh {
    let range = ranges[owners[at]];
    return bvh_view(range.first, range.count);
}

// Identify the children of each branch.
@group(0) @binding(11) var<storage, read_write> output_plan: array<BvhBranch>;
@compute @workgroup_size(64)
fn link(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.items { return; }
    let tree = tree_of(at);
    bvh_build_plan(tree, at - tree.offset, tree.offset, &items, &output_plan);
}

// Combine child bounds one level at a time, from leaves to roots.
@group(0) @binding(12) var<storage, read> plan: array<BvhBranch>;
@group(0) @binding(13) var<storage, read_write> nodes: array<BvhNode>;
@compute @workgroup_size(64)
fn fit(@builtin(global_invocation_id) id: vec3u) {
    let at = item(id);
    if at >= params.items { return; }
    let tree = tree_of(at);
    bvh_refit(tree, at - tree.offset, params.level, tree.offset, &items, &plan, &nodes);
}
