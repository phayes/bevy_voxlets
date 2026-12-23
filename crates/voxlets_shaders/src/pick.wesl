// Chooses which meshlets to draw. Run `places`, `groups_in_view` and `meshlets_in_view` for
// every batch, in that order, with `plan` after each of them.
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{in_view, meshlet_view, picks_meshlet, sees_meshlet, visits_node};
import pecania::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode};
import package::drawing::{Batch, Item, Pair, Placed, TWO_SIDED};
import package::scene::part_seed;
import nibe_gpu::geom::plane::Plane;

// How far each batch has come. The first four words are the arguments of its draw call.
struct Counts {
    corners: u32,
    instances: u32,
    first_corner: u32,
    first_instance: u32,
    placed: atomic<u32>,
    found: atomic<u32>,
    visible: atomic<u32>,
    // Things that didn't fit in their lists. This stays zero unless the CPU's limits are wrong.
    missed: atomic<u32>,
}
// Workgroups for `groups`, then for `meshlets`.
struct Steps { groups: vec4u, meshlets: vec4u }

@group(0) @binding(0) var<uniform> batch: Batch;
@group(0) @binding(1) var<storage, read_write> counts: array<Counts>;
@group(0) @binding(2) var<storage, read_write> placed: array<Placed>;
// A placement and a group.
@group(0) @binding(3) var<storage, read_write> found: array<vec2u>;
// A placement and a meshlet.
@group(0) @binding(4) var<storage, read_write> visible: array<vec2u>;
@group(0) @binding(5) var<storage, read> batches: array<Batch>;
@group(0) @binding(6) var<storage, read_write> steps: array<Steps>;

@group(0) @binding(7) var<storage, read> pairs: array<Pair>;
@group(0) @binding(8) var<storage, read> items: array<Item>;
// The voxels' share of every part, from `share.wesl`.
@group(0) @binding(9) var<storage, read> shares: array<u32>;

@group(1) @binding(2) var<storage, read> placements: array<mat4x4f>;
@group(1) @binding(3) var<storage, read> groups: array<MeshletGroup>;
// Groups with the largest errors first.
@group(1) @binding(4) var<storage, read> order: array<u32>;
@group(1) @binding(5) var<storage, read> meshlets: array<Meshlet>;
@group(1) @binding(6) var<storage, read> bounds: array<MeshletBounds>;

const THREADS: u32 = 64u;
// Workgroups in one row of a dispatch.
const ROW: u32 = 32768u;

fn rows(workgroups: u32) -> vec4u {
    if workgroups <= ROW { return vec4u(workgroups, 1u, 1u, 0u); }
    return vec4u(ROW, (workgroups + ROW - 1u) / ROW, 1u, 0u);
}

// Sets how much work the next step has. One thread per batch.
@compute @workgroup_size(1)
fn plan(@builtin(workgroup_id) id: vec3u) {
    if id.x >= batch.together { return; }
    let own = batches[batch.row + id.x];
    let n = min(atomicLoad(&counts[own.row].placed), own.most_placed);
    steps[own.row].groups = rows((n * own.tests + THREADS - 1u) / THREADS);
    steps[own.row].meshlets = rows(min(atomicLoad(&counts[own.row].found), own.most_found));
    counts[own.row].corners = own.corners;
    counts[own.row].instances = min(atomicLoad(&counts[own.row].visible), own.most_visible);
}

// Tests whether each placement is in view. One workgroup per item.
@compute @workgroup_size(THREADS)
fn places(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let item = items[batch.first_item + id.x];
    if thread >= item.count { return; }
    let pair = pairs[item.pair];
    // Voxels may own some or all of the part's pixels.
    let share = shares[item.share];
    if share == 65535u { return; }
    let seed = part_seed(pair.seed, item.share - pair.first_share);
    let tag = (share << 16u) | (((seed ^ (seed >> 16u)) << 1u) & 65534u);
    let placement = item.first + thread;
    let view_from_mesh = pair.view_from_object * placements[placement];
    var view = meshlet_view(view_from_mesh, pair.clip_from_view, pair.image, pair.near, pair.threshold);
    if pair.shadow != 0u { view.frustum.planes[5] = Plane(vec3f(0.), 1.); }

    // The cone lets triangles face any way.
    let whole = MeshletBounds(batch.sphere, vec4f(0., 0., 0., 1.), batch.low, 0., batch.high);
    if !in_view(view, whole) { return; }
    let n = atomicAdd(&counts[batch.row].placed, 1u);
    if n >= batch.most_placed {
        atomicAdd(&counts[batch.row].missed, 1u);
        return;
    }
    let turned = determinant(mat3x3f(view_from_mesh[0].xyz, view_from_mesh[1].xyz, view_from_mesh[2].xyz)) < 0.;
    let flat = pair.clip_from_view;
    let flipped = flat[0].x * flat[1].y - flat[0].y * flat[1].x < 0.;
    placed[batch.first_placed + n] = Placed(
        view, pair.clip_from_view * view_from_mesh, pair.object, placement, u32(turned != flipped), tag,
    );
}

// Tests groups of meshlets. One thread per placement and group.
@compute @workgroup_size(THREADS)
fn groups_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = (id.y * ROW + id.x) * THREADS + thread;
    let place = i / batch.tests;
    if place >= min(atomicLoad(&counts[batch.row].placed), batch.most_placed) { return; }
    let at = batch.first_placed + place;
    let g = order[i % batch.tests];
    if !visits_node(placed[at].view, MeshletNode(groups[g].sphere, groups[g].error, 0u, 0u, g)) { return; }
    let n = atomicAdd(&counts[batch.row].found, 1u);
    if n >= batch.most_found {
        atomicAdd(&counts[batch.row].missed, 1u);
        return;
    }
    found[batch.first_found + n] = vec2u(at, g);
}

// Tests the meshlets in each group that was found. One workgroup per group.
@compute @workgroup_size(THREADS)
fn meshlets_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= min(atomicLoad(&counts[batch.row].found), batch.most_found) { return; }
    let own = found[batch.first_found + i];
    let view = placed[own.x].view;
    let first = groups[own.y].first_meshlet;
    for (var k = thread; k < groups[own.y].meshlet_count; k += THREADS) {
        let m = first + k;
        if !picks_meshlet(view, &groups, meshlets[m]) { continue; }
        if (batch.flags & TWO_SIDED) != 0u {
            if !in_view(view, bounds[m]) { continue; }
        } else if !sees_meshlet(view, bounds[m]) { continue; }
        let n = atomicAdd(&counts[batch.row].visible, 1u);
        if n >= batch.most_visible {
            atomicAdd(&counts[batch.row].missed, 1u);
            continue;
        }
        visible[batch.first_visible + n] = vec2u(own.x, m);
    }
}
