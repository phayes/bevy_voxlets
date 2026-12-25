// Shared layouts for selecting meshlets and drawing them in camera and shadow views.
import pecania::meshlets::cull::MeshletView;

public const TWO_SIDED: u32 = 1u;
public const COLOR_MAP: u32 = 2u;
public const NORMAL_MAP: u32 = 4u;
// Defer meshlets hidden behind other surfaces.
const SKIP_HIDDEN: u32 = 8u;
// The camera depth buffer already contains this frame's depths.
const NEW_DEPTH: u32 = 16u;
// Tint surfaces to identify meshlets, voxels and far meshes.
public const PAINTED: u32 = 32u;
// Fill a `Row` for every visible placement, for a material with its own pipelines.
const MATERIAL: u32 = 64u;
// Never draw these meshlets with an index buffer.
const UNINDEXED: u32 = 128u;

// Added to a meshlet's first triangle if one of its vertices has no normal. Such a vertex takes
// the normal of its triangle, so triangles can't share it.
const FLAT: u32 = 0x80000000u;
// Marks a vertex index that names a meshlet in the visible list and a vertex of that meshlet.
public const INDEXED: u32 = 0x80000000u;
// Marks a vertex index whose meshlet is in the list of those that the index buffer left out.
public const LEFT_OUT: u32 = 0x40000000u;

// One draw call for one mesh in one view. Each list reserves enough space for the
// largest possible selection.
public struct Batch {
    // The material's linear colour and opacity.
    color: vec4f,
    // The mesh's bounds.
    sphere: vec4f,
    low: vec3f,
    first_placed: u32,
    high: vec3f,
    most_placed: u32,
    // Maximum groups to test per placement, largest errors first.
    tests: u32,
    first_visible: u32,
    most_visible: u32,
    // Where the mesh starts in tables that it shares with others. The first number is for
    // `groups` and `order`, and the second for `meshlets` and `bounds`.
    mesh_groups: u32,
    mesh_meshlets: u32,
    // Mesh width in local units.
    width: f32,
    cutoff: f32,
    normal_scale: f32,
    flags: u32,
    // Corners to draw for every meshlet.
    corners: u32,
    // Two numbers that the app chose in `Formats::words`. Use them for constants in integer
    // targets, because Metal can write incorrect values when those are shader constants.
    words: vec2u,
    // Camera texture level bias. Negative values sharpen the image.
    sharpness: f32,
    // Camera sampling pattern for this frame. Shadows use zero.
    phase: u32,
    // Copied to each `Row`, for materials with their own pipelines.
    material: u32,
    mesh_flags: u32,
    // Projection from view space to clip space.
    clip_from_view: mat4x4f,
    // The image's size in pixels.
    image: vec2f,
    near: f32,
    // In shadow views, keep casters between the light and its near plane.
    shadow: u32,
    // The rest of the mesh's own material, without its texture maps.
    glow: vec3f,
    roughness: f32,
    metallic: f32,
    reflectance: f32,
    // Where the mesh's triangles start in the table that it shares with others.
    mesh_triangles: u32,
    // Where to list the meshlets that the index buffer leaves out, in the visible list.
    first_left_out: u32,
    // Offset of the first vertex colour in floats from the start of `vertices`, or zero if absent.
    first_vertex_color: u32,
    // Matrix index of the first group of tints in `placements`, or zero if absent.
    first_placement_color: u32,
    // Fills the space between two dynamic offsets.
    pad2: vec2u,
}

// An object in a view.
struct Pair {
    view_from_object: mat4x4f,
    // Transform from object space to the previous frame's clip space.
    last_clip_from_object: mat4x4f,
    // The largest error to accept, in pixels.
    threshold: f32,
    // Row of `objects`.
    object: u32,
    seed: u32,
    // First row of this object's pixel shares.
    first_share: u32,
    gauge: Gauge,
    // The furthest that a shader may move a vertex, in world units.
    reach: f32,
    // See `Placed.strengths`.
    strengths: u32,
    pad0: u32,
    pad1: u32,
    // Transforms from object space to world space, now and in the last frame.
    world: mat4x4f,
    previous: mat4x4f,
}

// Neighbouring batches whose meshes share their tables. They are selected together.
struct Run {
    // This run's row in `runs` and `steps`.
    row: u32,
    first_item: u32,
    items: u32,
    first_batch: u32,
    batches: u32,
    // The run's part of `found`.
    first_found: u32,
    most_found: u32,
    // The run's part of `hidden`.
    first_hidden: u32,
    most_hidden: u32,
    // The round that this run belongs to.
    round: u32,
    // The number of triangles that fit in the index buffer.
    most_triangles: u32,
    // Fills the space between two dynamic offsets.
    @size(212) pad: u32,
}

// Camera and shadow views use the same camera scale to estimate placement size.
struct Gauge {
    // Camera position in object space. A zero w indicates parallel rays.
    eye: vec4f,
    // Pixels per unit, at a distance of one for a perspective camera.
    scale: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

// Consecutive placements of one object part in one view.
struct Item {
    pair: u32,
    first: u32,
    count: u32,
    share: u32,
    // Screen width in pixels at half fade. Zero if no placement in this range has begun fading.
    fade_out: f32,
    // Rows of `order` to test for each placement.
    first_group: u32,
    groups: u32,
    // Where the mesh's vertices start.
    first_vertex: u32,
    // The batch that draws these placements.
    batch: u32,
}

// A placement that is in view.
public struct Placed {
    view: MeshletView,
    clip_from_mesh: mat4x4f,
    last_clip_from_mesh: mat4x4f,
    object: u32,
    placement: u32,
    // A reflection reverses the order of triangle corners on screen.
    mirrored: u32,
    // Fraction and pattern of pixels that `volume_pixel` skips during a switch or fade.
    tag: u32,
    // Rows of `order` to test, and the vertex offset copied from the source Item.
    first_group: u32,
    groups: u32,
    first_vertex: u32,
    // How much of its movement the object makes, now in the low half and in the last frame in
    // the high half. Each half goes from 0 to 65535.
    strengths: u32,
    // The object's origin in the world, now and in the last frame.
    root: vec3f,
    // The furthest that a vertex may move, in world units.
    reach: f32,
    last_root: vec3f,
    // The batch that draws this placement, and copies of its values.
    batch: u32,
    // How much larger movement makes the mesh's bounds on every side, in mesh units.
    grow: vec3f,
    flags: u32,
    first_visible: u32,
    most_visible: u32,
    mesh_groups: u32,
    mesh_meshlets: u32,
}

// `custom` carries two unsigned integers per object from the app to its shaders.
public struct Object { world: mat4x4f, previous: mat4x4f, custom: vec2u }

// What the shaders of a material with its own pipelines read about one placement. The layout
// must match `Mesh` in Bevy's `mesh_types.wesl`.
public struct Row {
    // Rows of the transforms from mesh space to world space, now and in the last frame.
    world: mat3x4f,
    previous: mat3x4f,
    // The nine numbers of the inverse transpose, for turning normals.
    turn: mat2x4f,
    turn_last: f32,
    flags: u32,
    // Optional placement tint packed as `rgb9e5ufloat`. This reuses a field Bevy reserves
    // for lightmaps, which meshlets do not use.
    color: u32,
    lightmap: u32,
    first_vertex: u32,
    skin: u32,
    // The material's slot in the low half. The high half is for lightmaps.
    material: u32,
    // The voxels' share and pattern, as in `Placed`. Bit 0 is set if the pattern changes
    // from frame to frame.
    tag: u32,
    morph: u32,
    metadata: u32,
}
