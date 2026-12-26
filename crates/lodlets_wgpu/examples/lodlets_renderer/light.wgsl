// This app's own drawing: a flat ground, and the light on everything.

struct Light {
    clip_from_world: mat4x4f,
    world_from_clip: mat4x4f,
    // From world space to the shadow map.
    shadow_from_world: mat4x4f,
    // Unit vector towards the sun.
    sun: vec4f,
    // Position of the camera.
    eye: vec4f,
}

@group(0) @binding(0) var<uniform> light: Light;
@group(1) @binding(0) var colors: texture_2d<f32>;
@group(1) @binding(1) var normals: texture_2d<f32>;
@group(1) @binding(2) var depths: texture_depth_2d;
@group(1) @binding(3) var shadows: texture_depth_2d;

struct Ground {
    @location(0) color: vec4f,
    @location(1) normal: vec4f,
    @location(2) motion: vec2f,
}

@vertex
fn ground_corner(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32(index & 1u), f32(index >> 1u)) * 2. - 1.;
    return light.clip_from_world * vec4f(1000. * corner.x, 0., 1000. * corner.y, 1.);
}

@fragment
fn ground() -> Ground {
    // The camera stands still in this app, so nothing on the ground moves.
    return Ground(vec4f(0.21, 0.19, 0.11, 1.), vec4f(0.5, 1., 0.5, 0.), vec2f(0.));
}

@vertex
fn whole_image(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32(index & 1u), f32(index >> 1u)) * 4. - 1., 0., 1.);
}

// The stored layer can extend beyond the current shadow map. Add the texel offset to find
// the stored depth, then scale and offset that depth to match the current map.
struct Shift { texels: vec2i, scale: f32, add: f32 }
@group(0) @binding(0) var layer: texture_depth_2d;
@group(0) @binding(1) var<uniform> shift: Shift;

// Merge stored shadows with this frame's shadows. At each pixel, the depth test keeps
// the surface closest to the sun.
@fragment
fn join(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {
    let stored = textureLoad(layer, vec2i(at.xy) + shift.texels, 0);
    if stored == 0. { discard; }
    return clamp(stored * shift.scale + shift.add, 0., 1.);
}

@fragment
fn shine(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(at.xy);
    let sky = vec3f(0.35, 0.55, 0.85);
    // Depth is reversed, so nothing was drawn where it's 0.
    let depth = textureLoad(depths, pixel, 0);
    if depth == 0. { return vec4f(sky, 1.); }

    let image = vec2f(textureDimensions(depths));
    let clip = vec4f(at.xy / image * vec2f(2., -2.) + vec2f(-1., 1.), depth, 1.);
    let point = light.world_from_clip * clip;
    let world = point.xyz / point.w;
    let color = textureLoad(colors, pixel, 0);
    let normal = textureLoad(normals, pixel, 0);

    // Light that shines through a leaf arrives from the other side.
    let n = normalize(normal.xyz * 2. - 1.);
    let facing = dot(n, light.sun.xyz);
    let direct = max(facing, 0.) + normal.w * max(-facing, 0.);

    // Smooth surfaces also reflect the sun.
    let to_eye = normalize(light.eye.xyz - world);
    let half_way = normalize(to_eye + light.sun.xyz);
    let power = 2. / pow(color.w, 4.);
    let shine = 0.04 * (power + 8.) / 8. * pow(max(dot(n, half_way), 0.), power) * max(facing, 0.);

    let sun = vec3f(3., 2.8, 2.4) * lit(world);
    let ambient = sky * (0.35 + 0.25 * n.y);
    let result = color.xyz * (sun * direct + ambient) + sun * shine;
    return vec4f(result / (1. + result), 1.);
}

// Fraction of the sunlight that reaches a point, averaged over nearby shadow map pixels.
fn lit(world: vec3f) -> f32 {
    let place = light.shadow_from_world * vec4f(world, 1.);
    let size = vec2i(textureDimensions(shadows));
    let at = vec2i(floor((place.xy * vec2f(0.5, -0.5) + 0.5) * vec2f(size)));
    if any(at < vec2i(1)) || any(at >= size - 1) { return 1.; }
    var sum = 0.;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let caster = textureLoad(shadows, at + vec2i(x, y), 0);
            sum += select(1., 0., caster > place.z + 0.0015);
        }
    }
    return sum / 9.;
}
