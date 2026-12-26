// Mark assigned pixels across each voxel box, even where a ray would miss the voxels. Run `share`
// and `rest` separately to check for gaps and overlaps.
import lodlets_core::scene::REST;
import voxlets::hits::{Box, box_corner, shadow_hit};
import voxlets::voxels::{items, owns};

// Use the same uniform as `camera_hit`. Its Y component shifts the pattern each frame.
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

// Mark every pixel in the box of the shared tree voxels, whoever it's assigned to.
@fragment
fn share_box(in: Box) -> Output { return cover(in, 0u); }

// Mark every pixel in the boxes of the leaves.
@fragment
fn rest_box(in: Box) -> Output { return cover(in, REST); }

@fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
