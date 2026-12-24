// What this app stores for every pixel, before `light.wgsl` lights it.
import lodlets_core::surface::Surface;

struct Output {
    // Colour, then roughness.
    @location(0) color: vec4f,
    // Normal, then how much light shines through from behind.
    @location(1) normal: vec4f,
    // How far the point moved across the image, for temporal anti-aliasing or motion blur.
    @location(2) motion: vec2f,
}

fn store(own: Surface, thin: f32, motion: vec2f) -> Output {
    return Output(vec4f(own.color, own.roughness), vec4f(0.5 * own.normal + 0.5, thin), motion);
}
