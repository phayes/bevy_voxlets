// Bevy's deferred and shadow shaders for `StandardMaterial`, for parts that can fade. Apart
// from the calls to `fade`, keep these the same as `pbr.wesl` and `pbr_prepass.wesl` in Bevy.
import bevy_pbr::prepass::io::VertexOutput;
import bevy_lodlets::fade::fade;
@if(PREPASS_FRAGMENT)
import bevy_pbr::prepass::io::FragmentOutput;
@if(DEFERRED_PREPASS)
import bevy_pbr::{
    render::pbr_fragment::pbr_input_from_standard_material,
    render::pbr_functions::alpha_discard,
    deferred::functions::deferred_output,
    decal::clustered::apply_decals,
};
@if(!DEFERRED_PREPASS)
import bevy_pbr::render::pbr_prepass_functions::prepass_sample_color_and_alpha_discard;

@if(DEFERRED_PREPASS)
@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    fade(in);
    var pbr = pbr_input_from_standard_material(in, front);
    pbr.material.base_color = alpha_discard(
        pbr.material.flags, pbr.material.alpha_cutoff, pbr.material.base_color);
    apply_decals(&pbr);
    return deferred_output(in, pbr);
}

// Shadows need a fragment output only on GPUs that can't turn off depth clipping.
@if(!DEFERRED_PREPASS && PREPASS_FRAGMENT)
@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    fade(in);
    prepass_sample_color_and_alpha_discard(in);
    var out: FragmentOutput;
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION)
    out.frag_depth = in.unclipped_depth;
    return out;
}

@if(!PREPASS_FRAGMENT)
@fragment
fn fragment(in: VertexOutput) {
    fade(in);
    prepass_sample_color_and_alpha_discard(in);
}
