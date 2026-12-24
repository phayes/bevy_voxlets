// Shares each pixel between the meshlets and voxels of a combined model. Run `decide` once
// for a camera. Then run `fill` for the camera and each of its shadow maps to list the
// voxels to draw.
import package::scene::{Instance, far_seed, part_seed};

const NONE: u32 = 0xffffffffu;
// A share that the CPU left for `decide` to work out.
const UNDECIDED: u32 = 0xffffffffu;
const THREADS: u32 = 64u;
// Workgroups in one row of a dispatch.
const ROW: u32 = 32768u;
// The share that covers every sample.
const ALL: f32 = 65535.;
// How much the size of the finest voxel varies during the change, as a part of the size
// halfway. Both meshlets and voxels are drawn until it ends.
const WIDTH: f32 = 0.42;

// Voxels of one size.
struct Level {
    lower: vec3f,
    edge: f32,
    dims: vec3u,
    empty: u32,
    // The box around the voxels that hold something.
    low: vec3f,
    high: vec3f,
}

struct Part {
    // Finest first.
    first_level: u32,
    levels: u32,
    // How voxels store coverage, and whether far meshes include the part.
    flags: u32,
    // The size in pixels of the finest voxel halfway through the change to voxels.
    switch_size: f32,
}

struct Object {
    world: mat4x4f,
    inverse: mat4x4f,
    // Three rows.
    previous: mat3x4f,
    seed: u32,
    first_part: u32,
    parts: u32,
    // The most levels of any part.
    levels: u32,
    // The object's first row among the shares, and among the choices of the last frame.
    first_share: u32,
    old_share: u32,
    // The largest voxel to draw, in pixels.
    voxel_size: f32,
    // Which samples a far mesh leaves to the voxels in the camera, as a tag for
    // `volume_pixel`. NONE if there is no far mesh.
    far: u32,
}

const DIRECTIONAL: u32 = 1u;
const FAR: u32 = 2u;

struct Eye {
    clip_from_world: mat4x4f,
    viewport: vec4f,
    // Where the view's rays meet. The last number is zero if they are parallel instead.
    origin: vec4f,
    // The two words of the G-buffer that are the same for every surface.
    surface: vec2u,
    phase: u32,
    // Keeps the pattern of samples fixed to the object instead of the screen.
    anchored: u32,
    // Multiplies the size of voxels when choosing a level.
    bias: f32,
    shadow: u32,
    // Where this view's choices start in `state`, now and in the last frame, or NONE.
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
    // The first of the lists for this view and model, one for each part and level. Each has
    // `room` entries.
    first_list: u32,
    room: u32,
    first_count: u32,
}

@group(0) @binding(0) var<uniform> eye: Eye;
@group(0) @binding(1) var<storage, read> objects: array<Object>;
@group(0) @binding(2) var<storage, read> parts: array<Part>;
@group(0) @binding(3) var<storage, read> levels: array<Level>;
@group(0) @binding(4) var<storage, read> sights: array<Sight>;
// First the voxels' share of every part, from 0 to ALL. Then each view's choices: the level
// it uses for every part, plus one, or zero for none.
@group(0) @binding(5) var<storage, read_write> state: array<u32>;
@group(0) @binding(6) var<storage, read_write> items: array<Instance>;
// Four words for each draw call. The second is how many boxes of voxels to draw.
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> lists: array<u32>;

// Pixels per unit at a distance, for a matrix from the object's space to the image.
fn pixel_scale(m: mat4x4f, w: f32) -> f32 {
    let rows = transpose(m);
    let most = max(length(rows[0].xyz) * eye.viewport.z, length(rows[1].xyz) * eye.viewport.w);
    return most / (2. * max(w, 1e-5));
}

fn share(object: Object, part: Part) -> u32 {
    // Measure the finest voxel where the part is nearest to the eye. Distance, unlike depth,
    // stays the same when the camera turns. `Object::decide` in `voxels.rs` does the same.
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

// Works out how much of each part is drawn as voxels, where the CPU didn't. One workgroup
// per object.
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

// The part of the image that a box covers, and its nearest depth.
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
    // Leave room for rounding at a face.
    return Bounds(vec4f(least, most), nearest + 0.00002, !behind && !beyond && all(least < most));
}

// Where the object's corner is on the screen, as one number that wraps.
fn anchor(m: mat4x4f, lower: vec3f) -> u32 {
    let a = m * vec4f(lower, 1.);
    if a.w <= 1e-5 { return 0u; }
    let p = eye.viewport.xy + (a.xy / a.w * vec2f(0.5, -0.5) + 0.5) * eye.viewport.zw;
    let cell = vec2i(floor(p));
    return bitcast<u32>(cell.x) + 65537u * bitcast<u32>(cell.y);
}

// Lists the voxels of every part that has a share. One workgroup per sight.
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

        // A far mesh only takes over from parts that are all voxels already.
        var seed = part_seed(object.seed, p);
        if eye.shadow == 0u && object.far != NONE && (part.flags & FAR) != 0u {
            own = object.far >> 16u;
            if own == 0u { continue; }
            seed = far_seed(seed, object.far);
        }

        // Use the coarsest level that is fine enough. Changing the last choice needs a margin.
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
