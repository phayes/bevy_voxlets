// Writes the pairs and items of crowds, which the CPU handles as one object each. Run `pairs_of`
// and `items_of` before anything in `pick`.
import lodlets::layout::drawing::{Gauge, Item, Pair};
import lodlets::scene::Row;

// A view. Positions have two parts whose sum is more accurate than one number.
struct Seer {
    // Transform from world space to view space, without its translation.
    turn: mat4x4f,
    // Transform to the last frame's clip space for positions relative to `last_eye`.
    last_clip: mat4x4f,
    // Where the origin of view space is in the world.
    eye: vec4f,
    eye_rest: vec4f,
    last_eye: vec4f,
    last_eye_rest: vec4f,
    // Where the rays of the camera meet, even if this view is a shadow map. The first W is zero
    // for parallel rays.
    camera: vec4f,
    camera_rest: vec4f,
}
// At most 64 objects of a crowd in one view.
struct PairJob {
    // Where they start in `members`.
    first_member: u32,
    count: u32,
    first_pair: u32,
    seer: u32,
    threshold: f32,
    first_share: u32,
    scale: f32,
    reach: f32,
    strengths: u32,
    // The number of jobs, in every row, because the buffer can be longer.
    jobs: u32,
    pad0: u32,
    pad1: u32,
}
// The same placements in at most 64 objects of a crowd.
struct ItemJob {
    // The item of the first object. Those that follow have the next pairs.
    item: Item,
    first_item: u32,
    count: u32,
    // The number of jobs, as in `PairJob`.
    jobs: u32,
}

@group(0) @binding(0) var<storage, read> pair_jobs: array<PairJob>;
@group(0) @binding(1) var<storage, read> item_jobs: array<ItemJob>;
@group(0) @binding(2) var<storage, read> seers: array<Seer>;
// Rows of `objects`.
@group(0) @binding(3) var<storage, read> members: array<u32>;
@group(0) @binding(4) var<storage, read> objects: array<Row>;
@group(0) @binding(5) var<storage, read_write> pairs: array<Pair>;
@group(0) @binding(6) var<storage, read_write> items: array<Item>;

// Must match `SPREAD` in `gpu.rs`.
const THREADS: u32 = 64u;
// Maximum workgroups per row.
const ROW: u32 = 32768u;

// Moves the origin of world space. Nearby positions cancel exactly in the first step.
fn relative(m: mat4x4f, origin: vec4f, rest: vec4f) -> mat4x4f {
    return mat4x4f(m[0], m[1], m[2], vec4f((m[3].xyz - origin.xyz) - rest.xyz, 1.));
}

@compute @workgroup_size(THREADS)
fn pairs_of(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= pair_jobs[0].jobs || thread >= pair_jobs[i].count { return; }
    let job = pair_jobs[i];
    let seer = seers[job.seer];
    let member = members[job.first_member + thread];
    let object = objects[member];

    // The inverse without its translation takes directions to object space.
    let away = (seer.camera.xyz - object.world[3].xyz) + seer.camera_rest.xyz;
    let eye = object.inverse * vec4f(away, 0.);
    pairs[job.first_pair + thread] = Pair(
        seer.turn * relative(object.world, seer.eye, seer.eye_rest),
        seer.last_clip * relative(object.previous, seer.last_eye, seer.last_eye_rest),
        job.threshold, member, object.seed, job.first_share,
        Gauge(vec4f(eye.xyz, seer.camera.w), job.scale, 0., 0., 0.),
        job.reach, job.strengths, 0u, 0u, object.world, object.previous,
    );
}

@compute @workgroup_size(THREADS)
fn items_of(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= item_jobs[0].jobs || thread >= item_jobs[i].count { return; }
    var item = item_jobs[i].item;
    item.pair += thread;
    items[item_jobs[i].first_item + thread] = item;
}
