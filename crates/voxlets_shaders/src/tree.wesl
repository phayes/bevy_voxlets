// Build a search tree for one mesh. Run boxes once, then count, scan and
// scatter for each four-bit digit, starting with the least significant.
// Run arrange and link once each, then fit for levels 0 through 63 in order.
import nibe_gpu::geom::box::Box_3d_f32;
import nibe_gpu::spatial::bvh::BvhNode;
import nibe_gpu::spatial::bvh_build::{BvhBranch, BvhItem, bvh_branch, bvh_item, bvh_node, bvh_subtree};
import nibe_gpu::spatial::lbvh::{lbvh_common_prefix, lbvh_search_begin, lbvh_search_done, lbvh_search_probe, lbvh_search_result, lbvh_search_step};

// During sorting, `step` selects a bit offset. During fit, it selects a tree level.
struct Mesh { low: vec3f, count: u32, high: vec3f, first: u32, root: u32, step: u32 }
struct Vertex { p: vec3f, u: f32, v_n: vec4f, t: vec4f }

@group(0) @binding(0) var<uniform> mesh: Mesh;
@group(0) @binding(1) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(2) var<storage, read> faces: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> output_items: array<BvhItem>;
@group(0) @binding(4) var<storage, read_write> output_keys: array<u32>;
@group(0) @binding(5) var<storage, read_write> output_order: array<u32>;

// Use the centre of each bounding box to group nearby triangles when sorting.
@compute @workgroup_size(64)
fn boxes(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= mesh.count { return; }
    let face = faces[mesh.first + id.x];
    let a = vertices[face.x].p;
    let b = vertices[face.y].p;
    let c = vertices[face.z].p;
    let bounds = Box_3d_f32(min(min(a, b), c), max(max(a, b), c));
    let item = bvh_item(bounds, mesh.first + id.x, Box_3d_f32(mesh.low, mesh.high));
    output_items[id.x] = item;
    output_keys[id.x] = item.key;
    output_order[id.x] = id.x;
}

// Each block holds up to 256 triangles. Each digit has one bit per triangle.
// Counting earlier matches preserves the order of triangles with equal digits.
@group(0) @binding(6) var<storage, read> keys: array<u32>;
@group(0) @binding(7) var<storage, read> order: array<u32>;
@group(0) @binding(8) var<storage, read_write> histogram: array<u32>;
var<workgroup> masks: array<atomic<u32>, 128>;
var<workgroup> sums: array<u32, 256>;

fn block_count() -> u32 { return (mesh.count + 255u) / 256u; }
fn digit(at: u32) -> u32 { return extractBits(keys[order[at]], mesh.step, 4u); }
fn mark(at: u32, lane: u32) {
    if at < mesh.count { atomicOr(&masks[digit(at) * 8u + lane / 32u], 1u << (lane % 32u)); }
}

@compute @workgroup_size(256)
fn count(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    mark(256u * group.x + lane, lane);
    workgroupBarrier();
    if lane >= 16u { return; }
    var total = 0u;
    for (var k = 0u; k < 8u; k++) { total += countOneBits(atomicLoad(&masks[lane * 8u + k])); }
    histogram[lane * block_count() + group.x] = total;
}

@compute @workgroup_size(256)
fn scan(@builtin(local_invocation_index) lane: u32) {
    let size = 16u * block_count();
    let share = (size + 255u) / 256u;
    let first = min(size, lane * share);
    let end = min(size, first + share);
    var total = 0u;
    for (var i = first; i < end; i++) { total += histogram[i]; }
    sums[lane] = total;
    workgroupBarrier();
    if lane == 0u {
        var running = 0u;
        for (var i = 0u; i < 256u; i++) {
            let own = sums[i];
            sums[i] = running;
            running += own;
        }
    }
    workgroupBarrier();
    var running = sums[lane];
    for (var i = first; i < end; i++) {
        let own = histogram[i];
        histogram[i] = running;
        running += own;
    }
}

@group(0) @binding(9) var<storage, read> starts: array<u32>;
@compute @workgroup_size(256)
fn scatter(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let at = 256u * group.x + lane;
    mark(at, lane);
    workgroupBarrier();
    if at >= mesh.count { return; }
    let d = digit(at);
    let word = lane / 32u;
    var rank = countOneBits(atomicLoad(&masks[d * 8u + word]) & ((1u << (lane % 32u)) - 1u));
    for (var k = 0u; k < word; k++) { rank += countOneBits(atomicLoad(&masks[d * 8u + k])); }
    output_order[starts[d * block_count() + group.x] + rank] = order[at];
}

@group(0) @binding(10) var<storage, read> items: array<BvhItem>;
@compute @workgroup_size(64)
fn arrange(@builtin(global_invocation_id) id: vec3u) {
    if id.x < mesh.count { output_items[id.x] = items[order[id.x]]; }
}

// Split each range of sorted triangles into two child ranges.
@group(0) @binding(11) var<storage, read_write> output_plan: array<BvhBranch>;
@compute @workgroup_size(64)
fn link(@builtin(global_invocation_id) id: vec3u) {
    let node = id.x;
    if node + 1u >= mesh.count { return; }
    let code = items[node].key;
    var search = lbvh_search_begin(node, mesh.count);
    while !lbvh_search_done(search) {
        let other = lbvh_search_probe(search);
        search = lbvh_search_step(search, lbvh_common_prefix(code, node, items[other].key, other));
    }
    let range = lbvh_search_result(search);
    let prefix = lbvh_common_prefix(items[range.first].key, range.first, items[range.last].key, range.last);
    let branch = bvh_branch(range, prefix);
    // Write fields separately so we don't overwrite the link set by the parent.
    output_plan[node].split = branch.split;
    output_plan[node].level = branch.level;
    output_plan[node].flags = branch.flags;
    if node == 0u { output_plan[0].parent = 0u; }
    if (branch.flags & 1u) == 0u { output_plan[branch.split].parent = node; }
    if (branch.flags & 2u) == 0u { output_plan[branch.split + 1u].parent = node; }
}

// Combine child boxes into larger boxes, working up to the root.
@group(0) @binding(12) var<storage, read> plan: array<BvhBranch>;
@group(0) @binding(13) var<storage, read_write> tree: array<BvhNode>;
fn child(at: u32, leaf: bool) -> BvhItem {
    if leaf { return items[at]; }
    return bvh_subtree(at, tree[mesh.root + at]);
}
@compute @workgroup_size(64)
fn fit(@builtin(global_invocation_id) id: vec3u) {
    if id.x + 1u >= mesh.count { return; }
    let branch = plan[id.x];
    if branch.level != mesh.step { return; }
    let left = child(branch.split, (branch.flags & 1u) != 0u);
    let right = child(branch.split + 1u, (branch.flags & 2u) != 0u);
    tree[mesh.root + id.x] = bvh_node(branch, left, right);
}
