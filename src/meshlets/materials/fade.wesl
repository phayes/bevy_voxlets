// Share pixels between meshlets drawn with a Bevy material and the voxels that replace them.
import bevy_pbr::{
    prepass::io::VertexOutput,
    render::mesh_bindings::mesh,
};

// Keep binding 1 in sync with Bevy's prepass globals.
@if(DEFERRED_PREPASS)
@group(0) @binding(1) var<uniform> globals: bevy_render::globals::Globals;

// Call this first in a material's deferred and shadow fragment shaders. It discards pixels
// that belong to voxels, and thins out parts that fade in the distance.
fn fade(in: VertexOutput) {
    let tag = mesh[in.instance_index].tag;
    var phase = 0u;
    @if(DEFERRED_PREPASS)
    phase = select(0u, globals.frame_count, (tag & 1u) != 0u);
    if volume_pixel(in.position.xy, tag, phase) { discard; }
}
