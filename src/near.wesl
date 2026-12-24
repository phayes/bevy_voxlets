import bevy_pbr::{
    render::mesh_bindings::mesh,
    prepass::io::VertexOutput,
};
@if(PREPASS_FRAGMENT)
import bevy_pbr::prepass::io::FragmentOutput;
@if(DEFERRED_PREPASS)
import bevy_pbr::{
    render::pbr_fragment::pbr_input_from_standard_material,
    render::pbr_functions::alpha_discard,
    deferred::functions::deferred_output,
};
@if(!DEFERRED_PREPASS)
import bevy_pbr::render::pbr_prepass_functions::prepass_sample_color_and_alpha_discard;

// Keep binding 1 in sync with Bevy's prepass globals.
@if(DEFERRED_PREPASS)
@group(0) @binding(1) var<uniform> globals: bevy_render::globals::Globals;

// All surfaces of this instance must agree on who draws this pixel. If voxels own it,
// discard the triangle before writing depth, even if the ray misses every voxel.
fn relinquish(in: VertexOutput) {
    let tag = mesh[in.instance_index].tag;
    var phase = 0u;
    @if(DEFERRED_PREPASS)
    phase = select(0u, globals.frame_count, (tag & 1u) != 0u);
    if volume_pixel(in.position.xy, tag, phase) { discard; }
}

@if(DEFERRED_PREPASS)
@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, front);
    pbr.material.base_color = alpha_discard(
        pbr.material.flags, pbr.material.alpha_cutoff, pbr.material.base_color);
    relinquish(in);
    var out = deferred_output(in, pbr);
    @if(NORMAL_PREPASS)
    out.normal = vec4f(pbr.N * 0.5 + 0.5, 1.);
    return out;
}

@if(!DEFERRED_PREPASS && PREPASS_FRAGMENT)
@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    prepass_sample_color_and_alpha_discard(in);
    relinquish(in);
    var out: FragmentOutput;
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.frag_depth = in.unclipped_depth;
    @if(NORMAL_PREPASS)
    out.normal = vec4f(normalize(in.world_normal) * 0.5 + 0.5, 1.);
    @if(MOTION_VECTOR_PREPASS)
    out.motion_vector = bevy_pbr::render::pbr_prepass_functions::calculate_motion_vector(
        in.world_position, in.previous_world_position);
    return out;
}

@if(!PREPASS_FRAGMENT)
@fragment
fn fragment(in: VertexOutput) {
    prepass_sample_color_and_alpha_discard(in);
    relinquish(in);
}
