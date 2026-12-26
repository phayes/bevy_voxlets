// Choose a voxel size for every part and list the voxels to draw. Run `fill` for a camera and
// each shadow map after setting each part's voxel share. Models and voxel sizes can share a draw
// list when they use the same buffer and format.
import lodlets_core::scene::{CASTS, Instance, REST, Row, SOLID, far_seed, follow, part_seed};

const NONE: u32 = 0xffffffffu;
public const THREADS: u32 = 64u;
// Workgroups in one row of a dispatch.
public const ROW: u32 = 32768u;
// The share that covers every sample.
public const ALL: f32 = 65535.;

// Voxels of one size.
public struct Level {
    lower: vec3f,
    edge: f32,
    dims: vec3u,
    empty: u32,
    // Bounds of occupied voxels only.
    low: vec3f,
    // For loaded voxels, `field` is the buffer offset in 32-bit words and `list` selects a draw
    // list within the slice. Ignore both for unloaded voxels.
    field: u32,
    high: vec3f,
    list: u32,
}

public struct Part {
    // Finest first.
    first_level: u32,
    levels: u32,
    // DIRECTIONAL stores coverage per axis. SOLID hints that voxels are opaque. FAR allows a far
    // mesh to replace this part. LAGS means every piece has finer voxels loaded than the merged
    // part.
    flags: u32,
    // The size in pixels of the finest voxel halfway through the change to voxels. Only
    // shaders that calculate shares read this.
    switch_size: f32,
    // This level and all coarser ones are in memory.
    loaded: u32,
    // Number of following parts these voxels replace at full share.
    merges: u32,
    // Model index of the shared set that gradually takes over, or NONE.
    shared_by: u32,
}

const DIRECTIONAL: u32 = 1u;
const FAR: u32 = 2u;
const LAGS: u32 = 4u;

// Skip the individual pieces entirely.
const SKIP_PIECES: u32 = 0u;
// Request the pieces' voxels without drawing them.
const LOAD_PIECES: u32 = 1u;
// Prefer finer pieces when LAGS is set and no far mesh participates. Request both versions.
const DRAW_PIECES: u32 = 2u;

public struct Eye {
    clip_from_world: mat4x4f,
    viewport: vec4f,
    // Ray origin in world space. A zero w indicates parallel rays.
    origin: vec4f,
    // Two numbers that the app chose in `Formats::words`.
    words: vec2u,
    phase: u32,
    // Keeps the pattern of samples fixed to the object instead of the screen.
    anchored: u32,
    // Multiplies the size of voxels when choosing a level.
    bias: f32,
    shadow: u32,
    // Offsets into `state` for this view's current and previous choices, or NONE if absent.
    choices: u32,
    old_choices: u32,
    // The rows of `sights` to work through.
    first: u32,
    count: u32,
    // PAINTED_VOXELS or zero.
    paint: u32,
    // Multiplies `switch_size` for every part.
    voxel_switch: f32,
    // Offset into `counts` of the levels that `fill` wants, with one word per row of `parts`.
    wants: u32,
    // Depths between slices that are drawn one after the other, nearest first. Unused ones are
    // zero, which is the farthest. Each slice has its own draw lists.
    cuts: array<vec4f, 2>,
}

// An object in a view, or one with shares to calculate. The latter leave the next four numbers at
// zero.
public struct Sight {
    // Row of `objects`.
    object: u32,
    first_item: u32,
    // Offset of this view's first list. Each slice has `lists` lists, each holding up to `room`
    // indices into `items`.
    first_list: u32,
    room: u32,
    first_count: u32,
    first_part: u32,
    parts: u32,
    lists: u32,
    // Offset of the first part's share in `state`.
    first_share: u32,
    // Zero if the choices at the object's place belong to an earlier object.
    known: u32,
    // The largest voxel to draw, in pixels.
    voxel_size: f32,
    // Tag for `volume_pixel` identifying camera samples left to voxels during the change
    // to a far mesh. NONE when no far mesh participates.
    far: u32,
    // Maximum number of boxes reserved for this object in `items`.
    boxes: u32,
    // How to handle individual pieces when their merged part has a voxel share.
    pieces: u32,
}

@group(0) @binding(0) public var<uniform> eye: Eye;
@group(0) @binding(1) public var<storage, read> objects: array<Row>;
@group(0) @binding(2) public var<storage, read> parts: array<Part>;
@group(0) @binding(3) public var<storage, read> levels: array<Level>;
@group(0) @binding(4) public var<storage, read> sights: array<Sight>;
// Has each view's level choices at the places of all objects, then the voxel share (0 to ALL) of
// each part that a view might see. Another half has those of the previous frame.
// Store the level index plus one so zero can mean no choice.
@group(0) @binding(5) public var<storage, read_write> state: array<u32>;
@group(0) @binding(6) var<storage, read_write> items: array<Instance>;
// Four words for each draw call. The second is how many boxes of voxels to draw. Then, for each
// part, the finest level that any view wants, counted from the coarsest and starting at one.
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> lists: array<u32>;

// Pixels per object-space unit at projection scale w. Use w = 1 for parallel rays.
public fn pixel_scale(m: mat4x4f, w: f32) -> f32 {
    let rows = transpose(m);
    let most = max(length(rows[0].xyz) * eye.viewport.z, length(rows[1].xyz) * eye.viewport.w);
    return most / (2. * max(w, 1e-5));
}

// When a box straddles the light, clipping can miss shadows within roughly 0.1% of the distance
// from the light to its near plane.
const LIGHT_CUT: f32 = 0.001;

// Find the rectangle the box covers on screen. For the camera, cut the box at the near plane.
// For shadows, cut much closer to the light so nearby voxels can still cast shadows.
// An empty rectangle means the box is out of view.
fn clipped(m: mat4x4f, low: vec3f, high: vec3f) -> vec4f {
    let cut = select(1., LIGHT_CUT, eye.shadow != 0u);
    var least = vec2f(1e30);
    var most = vec2f(-1e30);
    // Trim each of the 12 box edges before projecting its endpoints onto the screen.
    for (var i = 0u; i < 12u; i++) {
        let along = vec3u(0u, 1u, 2u) == vec3u(i / 4u);
        let up = vec3u(0u, 1u, 2u) == vec3u((i / 4u + 1u) % 3u);
        let other = select(vec3u((i >> 1u) & 1u), vec3u(i & 1u), up) != vec3u(0u);
        let start = select(low, high, other & !along);
        let end = select(low, high, other | along);
        let a = m * vec4f(start, 1.);
        let b = m * vec4f(end, 1.);
        // Negative values mark endpoints on the camera side of the plane.
        let past = vec2f(a.w - cut * a.z, b.w - cut * b.z);
        if past.x < 0. && past.y < 0. { continue; }
        var p = a;
        var q = b;
        // Allow for rounding when calculating where a long edge crosses the plane.
        var margin = 0.;
        if past.x < 0. || past.y < 0. {
            var middle = mix(a, b, clamp(past.x / (past.x - past.y), 0., 1.));
            // At the crossing, w = cut * z. Keep rounding from making w zero before we divide.
            middle.w = max(middle.w, cut * middle.z);
            p = select(a, middle, past.x < 0.);
            q = select(b, middle, past.y < 0.);
            let size = max(abs(a), abs(b));
            margin = 1e-6 * max(max(size.x, size.y), max(size.z, size.w)) / middle.w;
        }
        least = min(least, min(p.xy / p.w, q.xy / q.w) - margin);
        most = max(most, max(p.xy / p.w, q.xy / q.w) + margin);
    }
    return whole_pixels(least, most);
}

// Round the rectangle out to pixel boundaries and clamp it to the viewport. This keeps GPU rounding
// from shifting the rays between corners. Leave room for rounding errors and up to half a pixel of
// jitter between frames.
fn whole_pixels(least: vec2f, most: vec2f) -> vec4f {
    let size = eye.viewport.zw;
    let low = floor((0.5 * least + 0.5) * size - 0.6);
    let high = ceil((0.5 * most + 0.5) * size + 0.6);
    let pixels = clamp(vec4f(low, high), vec4f(0.), size.xyxy);
    return 2. * pixels / size.xyxy - 1.;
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
    if crosses {
        let rect = clipped(m, low, high);
        return Bounds(rect, 1., !behind && !beyond && all(rect.xy < rect.zw));
    }
    let rect = whole_pixels(least, most);
    // Bias the nearest depth towards the viewer to allow for rounding at a face. With perspective,
    // depth gets tiny far away, so there most of the bias has to shrink with it.
    let biased = select(nearest + 0.00002, nearest * 1.001 + 0.000001, eye.origin.w != 0.);
    return Bounds(rect, biased, !behind && !beyond && all(rect.xy < rect.zw));
}

// Combine the projected corner's pixel coordinates into a wrapping sample offset.
fn anchor(m: mat4x4f, lower: vec3f) -> u32 {
    let a = m * vec4f(lower, 1.);
    if a.w <= 1e-5 { return 0u; }
    let p = eye.viewport.xy + (a.xy / a.w * vec2f(0.5, -0.5) + 0.5) * eye.viewport.zw;
    let cell = vec2i(floor(p));
    return bitcast<u32>(cell.x) + 65537u * bitcast<u32>(cell.y);
}

// List visible parts with a nonzero voxel share. Use one workgroup for every THREADS objects in
// this view.
@compute @workgroup_size(THREADS)
fn fill(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = (id.y * ROW + id.x) * THREADS + thread;
    if i >= eye.count { return; }
    let sight = sights[eye.first + i];
    let object = objects[sight.object];
    let m = eye.clip_from_world * object.world;
    let previous = transpose(object.previous);
    var boxes = 0u;
    var next = 0u;
    // First index past the pieces covered by the current merged part.
    var merged = 0u;
    for (var p = 0u; p < sight.parts; p = next) {
        next = p + 1u;
        let part = parts[sight.first_part + p];
        var own = state[sight.first_share + p];
        if own == 0u || part.levels == 0u { continue; }

        // Hidden parts still request voxels. Without a far mesh, finer pieces can replace the
        // merged part while it loads.
        var hidden = p < merged;
        if part.merges != 0u {
            if sight.pieces == DRAW_PIECES && (part.flags & LAGS) != 0u && sight.far == NONE {
                hidden = true;
            } else if own == u32(ALL) {
                // A merge inside a shared set must not shorten the range hidden by the set.
                merged = max(merged, next + part.merges);
                if sight.pieces == SKIP_PIECES { next += part.merges; }
            }
        }

        // Draw only the samples the shared set has yet to take over.
        var seed = part_seed(object.seed, p);
        var rest = 0u;
        if part.shared_by != NONE {
            let taken = state[sight.first_share + part.shared_by];
            if taken != 0u && taken != u32(ALL) {
                own = taken;
                rest = REST;
                seed = follow(seed, part_seed(object.seed, part.shared_by));
            }
        }

        // A far mesh may take over only after the part has switched fully to voxels.
        // Shadow maps keep using the individual parts.
        if eye.shadow == 0u && sight.far != NONE && (part.flags & FAR) != 0u {
            own = sight.far >> 16u;
            if own == 0u { continue; }
            seed = far_seed(seed, sight.far);
        }

        // Pick the coarsest level within the pixel limit. A 10% margin around the previous
        // choice prevents repeated switches near a threshold.
        var last = 0u;
        if eye.old_choices != NONE && sight.known != 0u {
            last = state[eye.old_choices + object.place + p];
        }
        let finest = levels[part.first_level];
        let middle = finest.lower + 0.5 * finest.edge * vec3f(finest.dims);
        let scale = eye.bias * pixel_scale(m, abs((m * vec4f(middle, 1.)).w));
        var k = part.levels - 1u;
        while k > 0u {
            let margin = select(select(0.9, 1.1, k < last), 1., last == 0u);
            if levels[part.first_level + k].edge * scale <= sight.voxel_size * margin { break; }
            k -= 1u;
        }

        // Draw the nearest coarser voxels until the wanted ones are loaded.
        var drawn = max(k, part.loaded);
        while drawn != k && drawn + 1u < part.levels && levels[part.first_level + drawn].empty != 0u {
            drawn += 1u;
        }
        let level = levels[part.first_level + drawn];
        var low = level.low;
        var high = level.high;
        var empty = level.empty != 0u;
        // Include the finer level in the visibility test so a branch missing from the loaded level
        // can still trigger a request for finer voxels.
        if drawn != k && levels[part.first_level + k].empty == 0u {
            let wanted = levels[part.first_level + k];
            low = select(min(low, wanted.low), wanted.low, empty);
            high = select(max(high, wanted.high), wanted.high, empty);
            empty = false;
        }
        let bounds = project(m, low, high);
        if !empty && !bounds.seen { continue; }
        // Remember nothing about parts out of view, because the CPU leaves out some of them.
        state[eye.choices + object.place + p] = k + 1u;
        if empty { continue; }
        atomicMax(&counts[eye.wants + sight.first_part + p], part.levels - k);
        if hidden || level.empty != 0u { continue; }
        let item = sight.first_item + boxes;
        boxes += 1u;
        items[item] = Instance(
            object.world, object.inverse, mat3x4f(previous[0], previous[1], previous[2]),
            select(0u, anchor(m, finest.lower), eye.anchored != 0u), bounds.nearest, object.custom,
            bounds.rect, level.lower, level.edge, level.dims, (own << 16u) | (part.flags & (DIRECTIONAL | SOLID)) | eye.paint | rest | select(0u, CASTS, eye.shadow != 0u),
            seed, level.field, eye.words,
        );
        let depth = vec4f(clamp(bounds.nearest, 0., 1.));
        let behind = vec4u(depth < eye.cuts[0]) + vec4u(depth < eye.cuts[1]);
        let slice = dot(behind, vec4u(1u));
        let list = slice * sight.lists + level.list;
        let n = atomicAdd(&counts[4u * (sight.first_count + list) + 1u], 1u);
        lists[sight.first_list + list * sight.room + n] = item;
    }
}
