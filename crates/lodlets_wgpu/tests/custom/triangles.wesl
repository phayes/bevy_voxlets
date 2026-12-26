import lodlets::draw::meshlets::object_words;
// Store the two `custom` values in the red and green channels of the normal output.
import lodlets::draw::meshlets::{Corner, corner, given_away};

struct Output { @location(0) color: vec4f, @location(1) normal: vec4f, @location(2) motion: vec2f }

@vertex
fn vertex(@builtin(instance_index) instance: u32, @builtin(vertex_index) index: u32) -> Corner {
    return corner(instance, index);
}

@fragment
fn camera(in: Corner) -> Output {
    if given_away(in) { discard; }
    return Output(vec4f(0.), vec4f(vec2f(object_words(in)), 0., 255.) / 255., vec2f(0.));
}
