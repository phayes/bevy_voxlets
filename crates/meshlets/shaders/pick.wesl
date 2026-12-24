// For each batch, run `places`, `groups_in_view` and `meshlets_in_view` in that order.
// Run `plan` after each pass. Draw the visible meshlets before `hidden_in_view` rechecks
// the ones initially hidden against this frame's depth.
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{
    hides_meshlet_reversed, in_view, meshlet_view, picks_meshlet, sees_meshlet, visits_node,
};
import pecania::meshlets::layout::{Meshlet, MeshletGroup, MeshletNode};
import package::drawing::{
    Batch, Item, MATERIAL, NEW_DEPTH, Object, Pair, Placed, Row, SKIP_HIDDEN, TWO_SIDED,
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
    found: atomic<u32>,
    visible: atomic<u32>,
    // Entries dropped because a list exceeded its CPU allocation. Expect zero.
    missed: atomic<u32>,
    // Second draw arguments for meshlets that passed the new depth check.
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
// How many samples of every part something else draws, such as voxels, from 0 to 65535.
@group(0) @binding(9) var<storage, read> shares: array<u32>;
// Hidden placement and meshlet pairs use the same batch offsets as `visible`.
@group(0) @binding(10) var<storage, read_write> hidden: array<vec2u>;
// Farthest depth per image region. Use this frame's pyramid for NEW_DEPTH and
// `hidden_in_view`. Other checks use the previous frame.
@group(0) @binding(11) var pyramid: texture_2d<f32>;
@group(0) @binding(12) var<storage, read> objects: array<Object>;
// Rows for Bevy's materials, with the same indices as `placed`.
@group(0) @binding(13) var<storage, read_write> table: array<Row>;

@group(1) @binding(2) var<storage, read> placements: array<mat4x4f>;
@group(1) @binding(3) var<storage, read> groups: array<MeshletGroup>;
// Groups with the largest errors first.
@group(1) @binding(4) var<storage, read> order: array<u32>;
@group(1) @binding(5) var<storage, read> meshlets: array<Meshlet>;
@group(1) @binding(6) var<storage, read> bounds: array<MeshletBounds>;

const THREADS: u32 = 64u;
// Maximum workgroups per row.
const ROW: u32 = 32768u;

fn rows(workgroups: u32) -> vec4u {
    if workgroups <= ROW { return vec4u(workgroups, 1u, 1u, 0u); }
    return vec4u(ROW, (workgroups + ROW - 1u) / ROW, 1u, 0u);
}

// One thread per batch sets the next dispatch and draw sizes within the list limits.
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

// Fade range as a fraction of the placement's width at half visibility.
// Must match `plan.rs`.
const FADE: f32 = 0.42;

const NEAREST: f32 = 1e-5;

// Fraction of pixels to drop as the placement shrinks, from 0 (keep all) to 65535
// (fully faded). `stretch` includes the scale of the complete mesh transform.
fn faded(pair: Pair, placement: u32, stretch: f32, halfway: f32) -> u32 {
    var apart = 1.;
    if pair.gauge.eye.w != 0. {
        // View rotation preserves distance, so any view can measure this camera offset.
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

    // Keep anything that movement could bring into view.
    let object = objects[pair.object];
    let furthest = pair.reach * unpack2x16unorm(pair.strengths).x;
    var grow = vec3f(0.);
    if furthest > 0. {
        let turn = inverse_turn(object.world * placements[placement]);
        // Allow for rounding when the vertex shader does the same.
        let most = 1.001 * furthest;
        grow = most * vec3f(length(turn[0]), length(turn[1]), length(turn[2]));
        for (var i = 0u; i < 6u; i++) {
            view.frustum.planes[i].offset += most * length(turn * view.frustum.planes[i].normal);
        }
    }

    // Accept all triangle orientations when testing the whole placement.
    let whole = MeshletBounds(batch.sphere, vec4f(0., 0., 0., 1.), batch.low, 0., batch.high);
    if !in_view(view, whole) { return; }
    if item.fade_out > 0. {
        // Parts that fade have no voxels, so reuse the voxel share for missing pixels.
        // Give each placement a different pattern to avoid matching holes.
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
        pair.object, placement, u32(turned != flipped), tag, item.first_group, item.groups, item.first_vertex,
        pair.strengths, object.world[3].xyz, pair.reach, object.previous[3].xyz, 0u, grow, 0u,
    );
    if (batch.flags & MATERIAL) != 0u {
        table[batch.first_placed + n] =
            table_row(object.world * placements[placement], object.previous * placements[placement], tag);
    }
}

// The inverse transpose of a transform, without its translation. Its columns are the rows of
// the inverse.
fn inverse_turn(m: mat4x4f) -> mat3x3f {
    let sides = mat3x3f(cross(m[1].xyz, m[2].xyz), cross(m[2].xyz, m[0].xyz), cross(m[0].xyz, m[1].xyz));
    return sides * (1. / dot(m[0].xyz, sides[0]));
}

fn table_row(world: mat4x4f, previous: mat4x4f, tag: u32) -> Row {
    let now = transpose(world);
    let before = transpose(previous);
    let turn = inverse_turn(world);
    return Row(
        mat3x4f(now[0], now[1], now[2]), mat3x4f(before[0], before[1], before[2]),
        mat2x4f(vec4f(turn[0], turn[1].x), vec4f(turn[1].yz, turn[2].xy)), turn[2].z,
        batch.mesh_flags, vec2u(0u), 0u, 0xffffffffu, 0xffff0000u | batch.material,
        tag | u32(batch.phase != 0u), 0xffffffffu, 0u,
    );
}

// One thread checks whether a group in a placement needs a closer look.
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

// One workgroup checks each surviving group's meshlets for detail and visibility.
@compute @workgroup_size(THREADS)
fn meshlets_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= min(atomicLoad(&counts[batch.row].found), batch.most_found) { return; }
    let own = found[batch.first_found + i];
    let view = placed[own.x].view;
    let grow = placed[own.x].grow;
    // Movement can turn triangles towards the camera, so don't skip any that face away.
    let any_side = (batch.flags & TWO_SIDED) != 0u || grow.x > 0.;
    // The mesh transform must match the frame that supplied the depth pyramid.
    var seen = placed[own.x].last_clip_from_mesh;
    if (batch.flags & NEW_DEPTH) != 0u { seen = placed[own.x].clip_from_mesh; }
    let first = groups[own.y].first_meshlet;
    for (var k = thread; k < groups[own.y].meshlet_count; k += THREADS) {
        let m = first + k;
        if !picks_meshlet(view, &groups, meshlets[m]) { continue; }
        if any_side {
            if !in_view(view, bounds[m]) { continue; }
        } else if !sees_meshlet(view, bounds[m]) { continue; }
        if (batch.flags & SKIP_HIDDEN) != 0u
            && hides_meshlet_reversed(pyramid, seen, grown(bounds[m], grow), 0.) {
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

// Bounds for testing depth, which use only the box.
fn grown(own: MeshletBounds, grow: vec3f) -> MeshletBounds {
    return MeshletBounds(own.sphere, own.cone, own.low - grow, own.area, own.high + grow);
}

// Draw `visible` before this pass. Each thread rechecks one hidden meshlet and
// writes newly visible ones over the previous list.
@compute @workgroup_size(THREADS)
fn hidden_in_view(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = (id.y * ROW + id.x) * THREADS + thread;
    if i >= min(atomicLoad(&counts[batch.row].hidden), batch.most_visible) { return; }
    let own = hidden[batch.first_visible + i];
    let now = grown(bounds[own.y], placed[own.x].grow);
    if hides_meshlet_reversed(pyramid, placed[own.x].clip_from_mesh, now, 0.) { return; }
    let n = atomicAdd(&counts[batch.row].late, 1u);
    visible[batch.first_visible + n] = own;
}
