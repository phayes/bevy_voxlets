// Run `places`, `groups_in_view` and `meshlets_in_view` in that order, once for every run of
// batches. After each, prepare the next step with `plan_groups`, `plan_meshlets`, or
// `plan_draws` and `plan_hidden`. Draw the visible meshlets before `hidden_in_view` rechecks the
// ones initially hidden against this frame's depth.
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{
    hides_meshlet_reversed, in_view, meshlet_view, picks_meshlet, sees_meshlet, visits_node,
};
import pecania::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode, NO_GROUP};
import package::drawing::{
    Batch, Item, MATERIAL, NEW_DEPTH, Pair, Placed, Row, Run, SKIP_HIDDEN, TWO_SIDED,
};
import lodlets_core::scene::{part_seed, placement_seed};
import nibe_gpu::geom::plane::Plane;

// Per-batch counts. The first four words must match the indirect draw arguments.
struct Counts {
    corners: u32,
    instances: u32,
    first_corner: u32,
    first_instance: u32,
    placed: atomic<u32>,
    // Groups for a whole run. Only its first batch counts them.
    found: atomic<u32>,
    visible: atomic<u32>,
    // Entries dropped because a list exceeded its CPU allocation. Expect zero.
    missed: atomic<u32>,
    // Second draw arguments for meshlets that passed the new depth check.
    late_corners: u32,
    late: atomic<u32>,
    first_late_corner: u32,
    first_late: u32,
    // Meshlets left out at first, for a whole run. Only its first batch counts them.
    hidden: atomic<u32>,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
// A run's workgroups for `groups_in_view`, `meshlets_in_view` and `hidden_in_view`.
struct Steps { groups: vec4u, meshlets: vec4u, hidden: vec4u }

// The run to work on. The plan entry points take the first run of a round.
@group(0) @binding(0) var<uniform> run: Run;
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
// How many samples of every part something else draws, such as voxels, from 0 to 65535.
@group(0) @binding(9) var<storage, read> shares: array<u32>;
// Placements and meshlets that may be hidden.
@group(0) @binding(10) var<storage, read_write> hidden: array<vec2u>;
// Farthest depth per image region. Use this frame's pyramid for NEW_DEPTH and
// `hidden_in_view`. Other checks use the previous frame.
@group(0) @binding(11) var pyramid: texture_2d<f32>;
// The first workgroup of `groups_in_view` that tests each batch, counted within its run.
@group(0) @binding(12) var<storage, read_write> starts: array<u32>;
// Rows for Bevy's materials, with the same indices as `placed`.
@group(0) @binding(13) var<storage, read_write> table: array<Row>;
@group(0) @binding(14) var<storage, read> runs: array<Run>;

@group(1) @binding(2) var<storage, read> placements: array<mat4x4f>;
@group(1) @binding(3) var<storage, read> groups: array<MeshletGroup>;
// Groups with the largest errors first.
@group(1) @binding(4) var<storage, read> order: array<u32>;
@group(1) @binding(5) var<storage, read> meshlets: array<Meshlet>;
@group(1) @binding(6) var<storage, read> bounds: array<MeshletBounds>;

const THREADS: u32 = 64u;
// Threads that share a group's meshlets in `meshlets_in_view`.
const MESHLET_THREADS: u32 = 32u;
// Maximum workgroups per row.
const ROW: u32 = 32768u;

fn rows(workgroups: u32) -> vec4u {
    if workgroups <= ROW { return vec4u(workgroups, 1u, 1u, 0u); }
    return vec4u(ROW, (workgroups + ROW - 1u) / ROW, 1u, 0u);
}

// Workgroups that each thread's share of a run's batches needs.
var<workgroup> sums: array<u32, THREADS>;

// One workgroup per run. Sets the size of `groups_in_view` and where each batch starts in it.
@compute @workgroup_size(THREADS)
fn plan_groups(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let row = run.row + id.x;
    let count = runs[row].batches;
    let share = (count + THREADS - 1u) / THREADS;
    let first = runs[row].first_batch + min(thread * share, count);
    let end = runs[row].first_batch + min((thread + 1u) * share, count);

    // Add up this thread's batches, then move them behind those of earlier threads.
    var sum = 0u;
    for (var b = first; b < end; b++) {
        starts[b] = sum;
        let n = min(atomicLoad(&counts[b].placed), batches[b].most_placed);
        sum += (n * batches[b].tests + THREADS - 1u) / THREADS;
    }
    sums[thread] = sum;
    workgroupBarrier();
    var before = 0u;
    for (var t = 0u; t < thread; t++) { before += sums[t]; }
    for (var b = first; b < end; b++) { starts[b] += before; }
    if thread == THREADS - 1u { steps[row].groups = rows(before + sum); }
}

// One workgroup per run.
@compute @workgroup_size(1)
fn plan_meshlets(@builtin(workgroup_id) id: vec3u) {
    let row = run.row + id.x;
    steps[row].meshlets = rows(min(atomicLoad(&counts[runs[row].first_batch].found), runs[row].most_found));
}

// One workgroup per batch sets the sizes of its draws within the list limits.
@compute @workgroup_size(1)
fn plan_draws(@builtin(workgroup_id) id: vec3u) {
    let row = run.first_batch + id.x;
    counts[row].corners = batches[row].corners;
    counts[row].instances = min(atomicLoad(&counts[row].visible), batches[row].most_visible);
    counts[row].late_corners = batches[row].corners;
}

// One workgroup per run.
@compute @workgroup_size(1)
fn plan_hidden(@builtin(workgroup_id) id: vec3u) {
    let row = run.row + id.x;
    let n = min(atomicLoad(&counts[runs[row].first_batch].hidden), runs[row].most_hidden);
    steps[row].hidden = rows((n + THREADS - 1u) / THREADS);
}

// Fade range as a fraction of the placement's width at half visibility.
// Must match `plan.rs`.
const FADE: f32 = 0.42;

const NEAREST: f32 = 1e-5;

// Fraction of pixels to drop as the placement shrinks, from 0 (keep all) to 65535
// (fully faded). `stretch` includes the scale of the complete mesh transform.
fn faded(row: u32, pair: Pair, placement: u32, stretch: f32, halfway: f32) -> u32 {
    var apart = 1.;
    if pair.gauge.eye.w != 0. {
        // View rotation preserves distance, so any view can measure this camera offset.
        let inside = (placements[placement] * vec4f(batches[row].sphere.xyz, 1.)).xyz;
        let away = pair.view_from_object * vec4f(inside - pair.gauge.eye.xyz, 0.);
        apart = max(length(away.xyz), NEAREST);
    }
    let width = batches[row].width * stretch * pair.gauge.scale / apart;
    let t = clamp(0.5 + (1. - width / halfway) / FADE, 0., 1.);
    return u32(round(65535. * t * t * (3. - 2. * t)));
}

// Tests whether each placement is in view. One workgroup per item of the run.
@compute @workgroup_size(THREADS)
fn places(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= run.items { return; }
    let item = items[run.first_item + i];
    let row = item.batch;
    // Batches that draw nothing have no room.
    if thread >= item.count || batches[row].most_placed == 0u { return; }
    let pair = pairs[item.pair];
    // Voxels may own some or all of the part's pixels.
    var share = shares[item.share];
    if share == 65535u { return; }
    var seed = part_seed(pair.seed, item.share - pair.first_share);
    let placement = item.first + thread;
    let view_from_mesh = pair.view_from_object * placements[placement];
    let flat = batches[row].clip_from_view;
    var view = meshlet_view(view_from_mesh, flat, batches[row].image, batches[row].near, pair.threshold);
    if batches[row].shadow != 0u { view.frustum.planes[5] = Plane(vec3f(0.), 1.); }

    // Keep anything that movement could bring into view.
    let furthest = pair.reach * unpack2x16unorm(pair.strengths).x;
    var grow = vec3f(0.);
    if furthest > 0. {
        let turn = inverse_turn(pair.world * placements[placement]);
        // Allow for rounding when the vertex shader does the same.
        let most = 1.001 * furthest;
        grow = most * vec3f(length(turn[0]), length(turn[1]), length(turn[2]));
        for (var i = 0u; i < 6u; i++) {
            view.frustum.planes[i].offset += most * length(turn * view.frustum.planes[i].normal);
        }
    }

    // Accept all triangle orientations when testing the whole placement.
    let whole = MeshletBounds(batches[row].sphere, vec4f(0., 0., 0., 1.), batches[row].low, 0., batches[row].high);
    if !in_view(view, whole) { return; }
    if item.fade_out > 0. {
        // Parts that fade have no voxels, so reuse the voxel share for missing pixels.
        // Give each placement a different pattern to avoid matching holes.
        share = faded(row, pair, placement, view.stretch, item.fade_out);
        if share == 65535u { return; }
        seed = placement_seed(seed, placement);
    }
    let tag = (share << 16u) | (((seed ^ (seed >> 16u)) << 1u) & 65534u);
    let n = atomicAdd(&counts[row].placed, 1u);
    if n >= batches[row].most_placed {
        atomicAdd(&counts[row].missed, 1u);
        return;
    }
    let turned = determinant(mat3x3f(view_from_mesh[0].xyz, view_from_mesh[1].xyz, view_from_mesh[2].xyz)) < 0.;
    let flipped = flat[0].x * flat[1].y - flat[0].y * flat[1].x < 0.;
    let at = batches[row].first_placed + n;
    placed[at] = Placed(
        view, flat * view_from_mesh, pair.last_clip_from_object * placements[placement],
        pair.object, placement, u32(turned != flipped), tag,
        batches[row].mesh_groups + item.first_group, item.groups, item.first_vertex,
        pair.strengths, pair.world[3].xyz, pair.reach, pair.previous[3].xyz, row, grow, batches[row].flags,
        batches[row].first_visible, batches[row].most_visible,
        batches[row].mesh_groups, batches[row].mesh_meshlets,
    );
    if (batches[row].flags & MATERIAL) != 0u {
        table[at] =
            table_row(row, pair.world * placements[placement], pair.previous * placements[placement], tag);
    }
}

// The inverse transpose of a transform, without its translation. Its columns are the rows of
// the inverse.
fn inverse_turn(m: mat4x4f) -> mat3x3f {
    let sides = mat3x3f(cross(m[1].xyz, m[2].xyz), cross(m[2].xyz, m[0].xyz), cross(m[0].xyz, m[1].xyz));
    return sides * (1. / dot(m[0].xyz, sides[0]));
}

fn table_row(row: u32, world: mat4x4f, previous: mat4x4f, tag: u32) -> Row {
    let now = transpose(world);
    let before = transpose(previous);
    let turn = inverse_turn(world);
    return Row(
        mat3x4f(now[0], now[1], now[2]), mat3x4f(before[0], before[1], before[2]),
        mat2x4f(vec4f(turn[0], turn[1].x), vec4f(turn[1].yz, turn[2].xy)), turn[2].z,
        batches[row].mesh_flags, vec2u(0u), 0u, 0xffffffffu, 0xffff0000u | batches[row].material,
        tag | u32(batches[row].phase != 0u), 0xffffffffu, 0u,
    );
}

// One thread checks whether a group in a placement needs a closer look.
@compute @workgroup_size(THREADS)
fn groups_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    // Find the last batch that starts at or before this workgroup.
    let workgroup_index = id.y * ROW + id.x;
    var row = run.first_batch;
    var end = row + run.batches;
    while end - row > 1u {
        let middle = (row + end) / 2u;
        if starts[middle] <= workgroup_index { row = middle; } else { end = middle; }
    }

    let i = (workgroup_index - starts[row]) * THREADS + thread;
    let tests = batches[row].tests;
    let place = i / tests;
    if place >= min(atomicLoad(&counts[row].placed), batches[row].most_placed) { return; }
    let at = batches[row].first_placed + place;
    let own = i % tests;
    if own >= placed[at].groups { return; }
    let g = placed[at].mesh_groups + order[placed[at].first_group + own];
    if !visits_node(placed[at].view, MeshletNode(groups[g].sphere, groups[g].error, 0u, 0u, g)) { return; }
    let n = atomicAdd(&counts[run.first_batch].found, 1u);
    if n >= run.most_found {
        atomicAdd(&counts[run.first_batch].missed, 1u);
        return;
    }
    found[run.first_found + n] = vec2u(at, g);
}

// Reads a meshlet, with its groups counted from the start of the shared table.
fn meshlet_at(mesh_groups: u32, m: u32) -> Meshlet {
    var own = meshlets[m];
    if own.group != NO_GROUP { own.group += mesh_groups; }
    if own.source != NO_GROUP { own.source += mesh_groups; }
    return own;
}

// One workgroup checks each surviving group's meshlets for detail and visibility.
// It reads the view from its buffer for each test. A local copy is much slower on Apple GPUs.
@compute @workgroup_size(MESHLET_THREADS)
fn meshlets_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= min(atomicLoad(&counts[run.first_batch].found), run.most_found) { return; }
    let own = found[run.first_found + i];
    let grow = placed[own.x].grow;
    let flags = placed[own.x].flags;
    let row = placed[own.x].batch;
    // Movement can turn triangles towards the camera, so don't skip any that face away.
    let any_side = (flags & TWO_SIDED) != 0u || grow.x > 0.;
    // The mesh transform must match the frame that supplied the depth pyramid.
    var seen = placed[own.x].last_clip_from_mesh;
    if (flags & NEW_DEPTH) != 0u { seen = placed[own.x].clip_from_mesh; }
    let first = groups[own.y].first_meshlet;
    for (var k = thread; k < groups[own.y].meshlet_count; k += MESHLET_THREADS) {
        let m = placed[own.x].mesh_meshlets + first + k;
        let meshlet = meshlet_at(placed[own.x].mesh_groups, m);
        if !picks_meshlet(placed[own.x].view, &groups, meshlet) { continue; }
        if any_side {
            if !in_view(placed[own.x].view, bounds[m]) { continue; }
        } else if !sees_meshlet(placed[own.x].view, bounds[m]) { continue; }
        if (flags & SKIP_HIDDEN) != 0u
            && hides_meshlet_reversed(pyramid, seen, grown(bounds[m], grow), 0.) {
            let n = atomicAdd(&counts[run.first_batch].hidden, 1u);
            if n >= run.most_hidden {
                atomicAdd(&counts[run.first_batch].missed, 1u);
                continue;
            }
            hidden[run.first_hidden + n] = vec2u(own.x, first + k);
            continue;
        }
        let n = atomicAdd(&counts[row].visible, 1u);
        if n >= placed[own.x].most_visible {
            atomicAdd(&counts[row].missed, 1u);
            continue;
        }
        visible[placed[own.x].first_visible + n] = vec2u(own.x, first + k);
    }
}

// Bounds for testing depth, which use only the box.
fn grown(own: MeshletBounds, grow: vec3f) -> MeshletBounds {
    return MeshletBounds(own.sphere, own.cone, own.low - grow, own.area, own.high + grow);
}

// Draw `visible` before this pass. Each thread rechecks one hidden meshlet and
// writes newly visible ones over the previous list.
@compute @workgroup_size(THREADS)
fn hidden_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = (id.y * ROW + id.x) * THREADS + thread;
    if i >= min(atomicLoad(&counts[run.first_batch].hidden), run.most_hidden) { return; }
    let own = hidden[run.first_hidden + i];
    let now = grown(bounds[placed[own.x].mesh_meshlets + own.y], placed[own.x].grow);
    if hides_meshlet_reversed(pyramid, placed[own.x].clip_from_mesh, now, 0.) { return; }
    let row = placed[own.x].batch;
    let n = atomicAdd(&counts[row].late, 1u);
    if n >= placed[own.x].most_visible {
        // This count is also the size of the draw, so take it back.
        atomicSub(&counts[row].late, 1u);
        atomicAdd(&counts[row].missed, 1u);
        return;
    }
    visible[placed[own.x].first_visible + n] = own;
}
