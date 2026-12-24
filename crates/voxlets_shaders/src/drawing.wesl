// Tables shared by the shaders that choose and draw meshlets.
import pecania::meshlets::cull::MeshletView;

const TWO_SIDED: u32 = 1u;
const COLOR_MAP: u32 = 2u;
const NORMAL_MAP: u32 = 4u;
// Leave meshlets that other things hide for later.
const SKIP_HIDDEN: u32 = 8u;
// The camera's depth already shows this frame when the batch starts.
const NEW_DEPTH: u32 = 16u;
// Show what draws each surface instead of its own colour.
const PAINTED: u32 = 32u;

// One mesh in one view, drawn with one call. The CPU gives it a range in each list that is
// long enough for everything it could pick.
struct Batch {
    // The material's linear colour and opacity.
    color: vec4f,
    // The mesh's bounds.
    sphere: vec4f,
    low: vec3f,
    first_item: u32,
    high: vec3f,
    first_placed: u32,
    most_placed: u32,
    // The most groups that any of its placements tests, starting with the largest errors.
    tests: u32,
    first_found: u32,
    most_found: u32,
    first_visible: u32,
    most_visible: u32,
    // This batch's row in `counts` and `steps`.
    row: u32,
    // Batches that run together. Only the first one's value is used.
    together: u32,
    cutoff: f32,
    normal_scale: f32,
    flags: u32,
    // Corners to draw for every meshlet.
    corners: u32,
    // The two words of the G-buffer that are the same for every surface. Metal can write
    // wrong values when these are constants in the shader.
    surface: vec2u,
    // Added to the texture level that a camera would choose. Negative is sharper.
    sharpness: f32,
    // The frame's pattern of samples in the camera. Shadows use zero.
    phase: u32,
    // The view.
    clip_from_view: mat4x4f,
    // The image's size in pixels.
    image: vec2f,
    near: f32,
    // Keep what is between a light and its near plane, because it still casts a shadow.
    shadow: u32,
    // How wide the mesh looks, in its own units.
    width: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad: array<vec4u, 2>,
}
// An object in a view.
struct Pair {
    view_from_object: mat4x4f,
    // From the object to the image in the last frame.
    last_clip_from_object: mat4x4f,
    // The largest error to accept, in pixels.
    threshold: f32,
    object: u32,
    seed: u32,
    // The object's first row among the shares.
    first_share: u32,
    gauge: Gauge,
}

// Measures how large placements look to the camera, in this view and in its shadow maps.
struct Gauge {
    // Where the camera is, in the object's space. The last number is zero if its rays are
    // parallel.
    eye: vec4f,
    // Pixels per unit, at a distance of one for a perspective camera.
    scale: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

// Placements next to each other in the list, all in one part of an object and one view.
struct Item {
    pair: u32,
    first: u32,
    count: u32,
    share: u32,
    // How wide a placement looks to the camera, in pixels, when half of it has faded out. Zero
    // if none of these has started to fade.
    fade_out: f32,
    // Rows of `order` to test for each placement.
    first_group: u32,
    groups: u32,
    // Where the mesh's vertices start.
    first_vertex: u32,
}

// A placement that is in view.
struct Placed {
    view: MeshletView,
    clip_from_mesh: mat4x4f,
    last_clip_from_mesh: mat4x4f,
    object: u32,
    placement: u32,
    // Triangles appear to turn the other way.
    mirrored: u32,
    // The share of its pixels to leave out, for voxels or because it is fading out, and the
    // pattern to use, for `volume_pixel`.
    tag: u32,
    // The same as in its `Item`.
    first_group: u32,
    groups: u32,
    first_vertex: u32,
    pad: u32,
}

struct Object { world: mat4x4f, previous: mat4x4f }
