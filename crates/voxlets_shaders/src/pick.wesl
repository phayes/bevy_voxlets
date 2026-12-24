// Chooses which meshlets to draw. Run `places`, `groups_in_view` and `meshlets_in_view` for
// every batch, in that order, with `plan` after each of them. Meshlets that were hidden in the
// last frame are left out. Once everything else is drawn, `hidden_in_view` finds those that
// show now.
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{
    hides_meshlet_reversed, in_view, meshlet_view, picks_meshlet, sees_meshlet, visits_node,
};
import pecania::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode};
import package::drawing::{Batch, Item, NEW_DEPTH, Pair, Placed, SKIP_HIDDEN, TWO_SIDED};
import package::scene::{part_seed, placement_seed};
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
    // The arguments of a second draw call, for meshlets that turned out to show after all.
    late_corners: u32,
    late: atomic<u32>,
    first_late_corner: u32,
    first_late: u32,
    // Meshlets left out at first.
    hidden: atomic<u32>,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
// Workgroups for `groups_in_view`, `meshlets_in_view` and `hidden_in_view`.
struct Steps { groups: vec4u, meshlets: vec4u, hidden: vec4u }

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
// A placement and a meshlet, at the same places as in `visible`.
@group(0) @binding(10) var<storage, read_write> hidden: array<vec2u>;
// The farthest depth in each part of the image, from `pyramid.wesl`. It shows this
// frame for batches with NEW_DEPTH and in `hidden_in_view`, and the last frame otherwise.
@group(0) @binding(11) var pyramid: texture_2d<f32>;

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
    let hidden = min(atomicLoad(&counts[own.row].hidden), own.most_visible);
    steps[own.row].hidden = rows((hidden + THREADS - 1u) / THREADS);
    counts[own.row].late_corners = own.corners;
}

// How much the width of a placement varies while it fades out, as a part of the width halfway.
// The same as in `plan.rs`.
const FADE: f32 = 0.42;

const NEAREST: f32 = 1e-5;

// The share of its pixels, from 0 to 65535, that a placement has lost by being too small.
// `stretch` is how much the whole transform enlarges the mesh.
fn faded(pair: Pair, placement: u32, stretch: f32, halfway: f32) -> u32 {
    var apart = 1.;
    if pair.gauge.eye.w != 0. {
        // Every view turns the object without changing its size, so any view gives the
        // distance to the camera.
        let inside = (placements[placement] * vec4f(batch.sphere.xyz, 1.)).xyz;
        let away = pair.view_from_object * vec4f(inside - pair.gauge.eye.xyz, 0.);
        apart = max(length(away.xyz), NEAREST);
    }
    let width = batch.width * stretch * pair.gauge.scale / apart;
    let t = clamp(0.5 + (1. - width / halfway) / FADE, 0., 1.);
    return u32(round(65535. * t * t * (3. - 2. * t)));
}

// Tests whether each placement is in view. One workgroup per item.
@compute @workgroup_size(THREADS)
fn places(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let item = items[batch.first_item + id.x];
    if thread >= item.count { return; }
    let pair = pairs[item.pair];
    // Voxels may own some or all of the part's pixels.
    var share = shares[item.share];
    if share == 65535u { return; }
    var seed = part_seed(pair.seed, item.share - pair.first_share);
    let placement = item.first + thread;
    let view_from_mesh = pair.view_from_object * placements[placement];
    let flat = batch.clip_from_view;
    var view = meshlet_view(view_from_mesh, flat, batch.image, batch.near, pair.threshold);
    if batch.shadow != 0u { view.frustum.planes[5] = Plane(vec3f(0.), 1.); }

    // The cone lets triangles face any way.
    let whole = MeshletBounds(batch.sphere, vec4f(0., 0., 0., 1.), batch.low, 0., batch.high);
    if !in_view(view, whole) { return; }
    if item.fade_out > 0. {
        // Only parts without voxels fade out, so the share is free. Each placement gets its
        // own pattern, or they would all lose the same pixels.
        share = faded(pair, placement, view.stretch, item.fade_out);
        if share == 65535u { return; }
        seed = placement_seed(seed, placement);
    }
    let tag = (share << 16u) | (((seed ^ (seed >> 16u)) << 1u) & 65534u);
    let n = atomicAdd(&counts[batch.row].placed, 1u);
    if n >= batch.most_placed {
        atomicAdd(&counts[batch.row].missed, 1u);
        return;
    }
    let turned = determinant(mat3x3f(view_from_mesh[0].xyz, view_from_mesh[1].xyz, view_from_mesh[2].xyz)) < 0.;
    let flipped = flat[0].x * flat[1].y - flat[0].y * flat[1].x < 0.;
    placed[batch.first_placed + n] = Placed(
        view, flat * view_from_mesh, pair.last_clip_from_object * placements[placement],
        pair.object, placement, u32(turned != flipped), tag, item.first_group, item.groups, item.first_vertex, 0u,
    );
}

// Tests groups of meshlets. One thread per placement and group.
@compute @workgroup_size(THREADS)
fn groups_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = (id.y * ROW + id.x) * THREADS + thread;
    let place = i / batch.tests;
    if place >= min(atomicLoad(&counts[batch.row].placed), batch.most_placed) { return; }
    let at = batch.first_placed + place;
    let own = i % batch.tests;
    if own >= placed[at].groups { return; }
    let g = order[placed[at].first_group + own];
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
    // Look where the meshlets were when the pyramid was made.
    var seen = placed[own.x].last_clip_from_mesh;
    if (batch.flags & NEW_DEPTH) != 0u { seen = placed[own.x].clip_from_mesh; }
    let first = groups[own.y].first_meshlet;
    for (var k = thread; k < groups[own.y].meshlet_count; k += THREADS) {
        let m = first + k;
        if !picks_meshlet(view, &groups, meshlets[m]) { continue; }
        if (batch.flags & TWO_SIDED) != 0u {
            if !in_view(view, bounds[m]) { continue; }
        } else if !sees_meshlet(view, bounds[m]) { continue; }
        if (batch.flags & SKIP_HIDDEN) != 0u
            && hides_meshlet_reversed(pyramid, seen, bounds[m], 0.) {
            let n = atomicAdd(&counts[batch.row].hidden, 1u);
            if n >= batch.most_visible {
                atomicAdd(&counts[batch.row].missed, 1u);
                continue;
            }
            hidden[batch.first_visible + n] = vec2u(own.x, m);
            continue;
        }
        let n = atomicAdd(&counts[batch.row].visible, 1u);
        if n >= batch.most_visible {
            atomicAdd(&counts[batch.row].missed, 1u);
            continue;
        }
        visible[batch.first_visible + n] = vec2u(own.x, m);
    }
}

// Tests the meshlets that were left out, one per thread. Those that show replace the ones in
// `visible`, which must have been drawn already.
@compute @workgroup_size(THREADS)
fn hidden_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = (id.y * ROW + id.x) * THREADS + thread;
    if i >= min(atomicLoad(&counts[batch.row].hidden), batch.most_visible) { return; }
    let own = hidden[batch.first_visible + i];
    if hides_meshlet_reversed(pyramid, placed[own.x].clip_from_mesh, bounds[own.y], 0.) { return; }
    let n = atomicAdd(&counts[batch.row].late, 1u);
    visible[batch.first_visible + n] = own;
}
