import lodlets::draw::voxlets::object_words;
// Store the two `custom` values in the red and green channels of the normal output.
// Set blue to distinguish voxel pixels from triangle pixels.
import lodlets::draw::voxlets::{Box, box_corner, camera_hit, shadow_hit};

struct Output {
    @location(0) color: vec4f,
    @location(1) normal: vec4f,
    @location(2) motion: vec2f,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Box {
    return box_corner(instance, index);
}

@fragment
fn camera(in: Box) -> Output {
    let hit = camera_hit(in, 0.);
    return Output(vec4f(0.), vec4f(vec2f(object_words(in)), 255., 255.) / 255., vec2f(0.), hit.depth);
}

@fragment
fn shadow(in: Box) -> @builtin(frag_depth) f32 { return shadow_hit(in); }
