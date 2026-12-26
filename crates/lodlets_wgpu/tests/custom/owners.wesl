// Mark assigned pixels across each voxel box, even where a ray would miss the voxels. Run `share`
// and `rest` separately to check for gaps and overlaps.
import lodlets::scene::REST;
import lodlets::draw::voxlets::{Box, box_corner, shadow_hit};
import lodlets::layout::voxel_view::{Line, line, trace};
import lodlets::voxlets::{EMPTY, items, owns};

// Indices into `items` in the order used by `box_corner`.
@group(0) @binding(18) var<storage, read> lists: array<u32>;
// As in `camera_hit`, `start.x` selects the first entry in `lists` and `start.y` shifts the
// sampling pattern between frames.
@group(0) @binding(19) var<uniform> start: vec4u;

struct Output { @location(0) color: vec4f, @location(1) normal: vec4f, @location(2) motion: vec2f }

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    return box_corner(instance, index);
}

fn fill(in: Box, kind: u32) -> Output {
    let item = items[in.item];
    if (item.flags & REST) != kind || !owns(item, in.at.xy, start.y) { discard; }
    // Encode the random seed as a colour so the test can count distinct seeds.
    return Output(unpack4x8unorm(item.seed), vec4f(1.), vec2f(0.));
}

// Mark pixels assigned to the shared tree voxels.
@fragment
fn share(in: Box) -> Output { return fill(in, 0u); }

// Mark the remaining pixels assigned to the leaves.
@fragment
fn rest(in: Box) -> Output { return fill(in, REST); }

fn cover(in: Box, kind: u32) -> Output {
    if (items[in.item].flags & REST) != kind { discard; }
    return Output(vec4f(1.), vec4f(1.), vec2f(0.));
}

// Mark the entire shared tree box, including pixels assigned to the leaves.
@fragment
fn share_box(in: Box) -> Output { return cover(in, 0u); }

// Mark the entire leaf boxes, including pixels assigned to the shared tree.
@fragment
fn rest_box(in: Box) -> Output { return cover(in, REST); }

// Draw a single rectangle enclosing each box for comparison with the individual faces.
@vertex
fn flat_vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    let item = lists[start.x + instance];
    let corner = vec2f((vec2u(0x32u, 0x2cu) >> vec2u(min(index, 5u))) & vec2u(1u));
    let rect = items[item].rect;
    let xy = select(mix(rect.xy, rect.zw, corner), rect.zw, index > 5u);
    let ray = line(items[item], xy, 1.);
    return Box(vec4f(xy, items[item].nearest, 1.), item, ray.near, ray.far);
}

// Mark only pixels where the ray hits a shared tree voxel.
@fragment
fn share_hits(in: Box) -> Output {
    let item = items[in.item];
    let hit = trace(item, Line(in.near, in.far), 0u, 0., item.field);
    if hit.offset == EMPTY { discard; }
    return cover(in, 0u);
}

@fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
