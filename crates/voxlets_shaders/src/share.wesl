// Split samples between meshlets and voxels. Run `decide` once per camera before running
// `fill` for that camera and each shadow map. They share the split but choose levels separately.
import package::scene::{Instance, far_seed, part_seed};

const NONE: u32 = 0xffffffffu;
// The CPU left this part's voxel share for `decide` to calculate.
const UNDECIDED: u32 = 0xffffffffu;
const THREADS: u32 = 64u;
// Workgroups in one row of a dispatch.
const ROW: u32 = 32768u;
// The share that covers every sample.
const ALL: f32 = 65535.;
// Width of the transition as a fraction of the finest voxel's pixel size at the midpoint.
// Both meshlets and voxels draw during the transition.
const WIDTH: f32 = 0.42;

// Voxels of one size.
struct Level {
    lower: vec3f,
    edge: f32,
    dims: vec3u,
    empty: u32,
    // Bounds of occupied voxels only.
    low: vec3f,
    high: vec3f,
}

struct Part {
    // Finest first.
    first_level: u32,
    levels: u32,
    // DIRECTIONAL selects per-axis coverage. FAR includes this part in far meshes.
    flags: u32,
    // The size in pixels of the finest voxel halfway through the change to voxels.
    switch_size: f32,
}

struct Object {
    world: mat4x4f,
    inverse: mat4x4f,
    // Three rows of the previous frame's transform.
    previous: mat3x4f,
    seed: u32,
    first_part: u32,
    parts: u32,
    // Maximum level count across parts, used as the draw list stride.
    levels: u32,
    // Offsets of the object's first part this frame and last frame.
    first_share: u32,
    old_share: u32,
    // The largest voxel to draw, in pixels.
    voxel_size: f32,
    // Tag for `volume_pixel` identifying camera samples left to voxels during the change
    // to a far mesh. NONE when no far mesh participates.
    far: u32,
}

const DIRECTIONAL: u32 = 1u;
const FAR: u32 = 2u;

struct Eye {
    clip_from_world: mat4x4f,
    viewport: vec4f,
    // Ray origin in world space. A zero w indicates parallel rays.
    origin: vec4f,
    // Two G-buffer words shared by all surfaces.
    surface: vec2u,
    phase: u32,
    // Keeps the pattern of samples fixed to the object instead of the screen.
    anchored: u32,
    // Multiplies the size of voxels when choosing a level.
    bias: f32,
    shadow: u32,
    // Offsets into `state` for this view's current and previous choices, or NONE if absent.
    choices: u32,
    old_choices: u32,
    // The rows to work through, in `objects` for `decide` and in `sights` for `fill`.
    first: u32,
    count: u32,
    // PAINTED_VOXELS or zero.
    paint: u32,
    // Multiplies the size at which every part changes to voxels.
    voxel_switch: f32,
}

// An object in a view.
struct Sight {
    object: u32,
    first_item: u32,
    // First list offset for this view and model. Each combination of part and level
    // has a list with space for `room` indices into `items`.
    first_list: u32,
    room: u32,
    first_count: u32,
}

@group(0) @binding(0) var<uniform> eye: Eye;
@group(0) @binding(1) var<storage, read> objects: array<Object>;
@group(0) @binding(2) var<storage, read> parts: array<Part>;
@group(0) @binding(3) var<storage, read> levels: array<Level>;
@group(0) @binding(4) var<storage, read> sights: array<Sight>;
// Store each part's voxel share (0 to ALL) first, then each view's level choices.
// Store the level index plus one so zero can mean no choice.
@group(0) @binding(5) var<storage, read_write> state: array<u32>;
@group(0) @binding(6) var<storage, read_write> items: array<Instance>;
// Four words for each draw call. The second is how many boxes of voxels to draw.
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> lists: array<u32>;

// Pixels per object-space unit at projection scale w. Use w = 1 for parallel rays.
fn pixel_scale(m: mat4x4f, w: f32) -> f32 {
    let rows = transpose(m);
    let most = max(length(rows[0].xyz) * eye.viewport.z, length(rows[1].xyz) * eye.viewport.w);
    return most / (2. * max(w, 1e-5));
}

fn share(object: Object, part: Part) -> u32 {
    // Match `Object::decide` in `voxels.rs`. Measure the finest voxel at the nearest point
    // of the occupied box. Use distance so turning the camera does not change the split.
    let finest = levels[part.first_level];
    var apart = 1.;
    if eye.origin.w != 0. {
        let inside = (object.inverse * vec4f(eye.origin.xyz, 1.)).xyz;
        let nearest = clamp(inside, finest.low, finest.high);
        apart = length((object.world * vec4f(nearest - inside, 0.)).xyz);
    }
    let size = finest.edge * pixel_scale(eye.clip_from_world * object.world, apart);
    let t = clamp(0.5 + (1. - size / (part.switch_size * eye.voxel_switch)) / WIDTH, 0., 1.);
    return u32(round(ALL * t * t * (3. - 2. * t)));
}

// One workgroup per object fills in only the shares the CPU left undecided.
@compute @workgroup_size(THREADS)
fn decide(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= eye.count { return; }
    let object = objects[eye.first + i];
    for (var p = thread; p < object.parts; p += THREADS) {
        let row = object.first_share + p;
        if state[row] == UNDECIDED { state[row] = share(object, parts[object.first_part + p]); }
    }
}

// Projected rectangle, nearest depth and visibility of a box.
struct Bounds { rect: vec4f, nearest: f32, seen: bool }

fn project(m: mat4x4f, low: vec3f, high: vec3f) -> Bounds {
    var least = vec2f(1e30);
    var most = vec2f(-1e30);
    var nearest = -1e30;
    var behind = true;
    var beyond = true;
    var crosses = false;
    for (var i = 0u; i < 8u; i++) {
        let corner = select(low, high, (vec3u(i, i >> 1u, i >> 2u) & vec3u(1u)) != vec3u(0u));
        let p = m * vec4f(corner, 1.);
        // Things in front of a light's near plane still cast shadows.
        behind &= p.z > p.w && eye.shadow == 0u;
        beyond &= p.z < 0.;
        if p.w <= 0. {
            crosses = true;
            continue;
        }
        least = min(least, p.xy / p.w);
        most = max(most, p.xy / p.w);
        nearest = max(nearest, p.z / p.w);
    }
    if crosses { return Bounds(vec4f(-1., -1., 1., 1.), 1., !behind && !beyond); }
    let pad = 4. / eye.viewport.zw;
    least = max(least - pad, vec2f(-1.));
    most = min(most + pad, vec2f(1.));
    // Bias the nearest depth towards the viewer to allow for rounding at a face.
    return Bounds(vec4f(least, most), nearest + 0.00002, !behind && !beyond && all(least < most));
}

// Combine the projected corner's pixel coordinates into a wrapping sample offset.
fn anchor(m: mat4x4f, lower: vec3f) -> u32 {
    let a = m * vec4f(lower, 1.);
    if a.w <= 1e-5 { return 0u; }
    let p = eye.viewport.xy + (a.xy / a.w * vec2f(0.5, -0.5) + 0.5) * eye.viewport.zw;
    let cell = vec2i(floor(p));
    return bitcast<u32>(cell.x) + 65537u * bitcast<u32>(cell.y);
}

// Use one workgroup per object in this view to list visible parts with a nonzero voxel share.
@compute @workgroup_size(THREADS)
fn fill(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= eye.count { return; }
    let sight = sights[eye.first + i];
    let object = objects[sight.object];
    let m = eye.clip_from_world * object.world;
    for (var p = thread; p < object.parts; p += THREADS) {
        let part = parts[object.first_part + p];
        var own = state[object.first_share + p];
        if own == 0u || part.levels == 0u { continue; }

        // A far mesh may take over only after the part has switched fully to voxels.
        // Shadow maps keep using the individual parts.
        var seed = part_seed(object.seed, p);
        if eye.shadow == 0u && object.far != NONE && (part.flags & FAR) != 0u {
            own = object.far >> 16u;
            if own == 0u { continue; }
            seed = far_seed(seed, object.far);
        }

        // Pick the coarsest level within the pixel limit. A 10% margin around the previous
        // choice prevents repeated switches near a threshold.
        var last = 0u;
        if eye.old_choices != NONE && object.old_share != NONE {
            last = state[eye.old_choices + object.old_share + p];
        }
        let finest = levels[part.first_level];
        let middle = finest.lower + 0.5 * finest.edge * vec3f(finest.dims);
        let scale = eye.bias * pixel_scale(m, abs((m * vec4f(middle, 1.)).w));
        var k = part.levels - 1u;
        while k > 0u {
            let margin = select(select(0.9, 1.1, k < last), 1., last == 0u);
            if levels[part.first_level + k].edge * scale <= object.voxel_size * margin { break; }
            k -= 1u;
        }
        state[eye.choices + object.first_share + p] = k + 1u;

        let level = levels[part.first_level + k];
        if level.empty != 0u { continue; }
        let bounds = project(m, level.low, level.high);
        if !bounds.seen { continue; }
        let item = sight.first_item + p;
        items[item] = Instance(
            object.world, object.inverse, object.previous,
            select(0u, anchor(m, finest.lower), eye.anchored != 0u), bounds.nearest, bounds.rect,
            level.lower, level.edge, level.dims, (own << 16u) | (part.flags & DIRECTIONAL) | eye.paint,
            seed, eye.phase, eye.surface,
        );
        let list = p * object.levels + k;
        let n = atomicAdd(&counts[4u * (sight.first_count + list) + 1u], 1u);
        lists[sight.first_list + list * sight.room + n] = item;
    }
}
