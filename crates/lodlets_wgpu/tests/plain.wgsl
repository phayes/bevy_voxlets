// Draws the tree's triangles before the bake, to a G-buffer like the example's.
@group(0) @binding(0) var<uniform> clip_from_world: mat4x4f;
@group(0) @binding(1) var<uniform> eye: vec4f;

struct Corner {
    @builtin(position) at: vec4f,
    @location(0) world: vec3f,
    @location(1) uv: vec2f,
    @location(2) normal: vec3f,
    @location(3) color: vec3f,
}

@vertex
fn corner(
    @location(0) position: vec3f, @location(1) uv: vec2f, @location(2) normal: vec3f,
    @location(3) color: vec3f,
) -> Corner {
    return Corner(clip_from_world * vec4f(position, 1.), position, uv, normal, color);
}

struct Output {
    @location(0) color: vec4f,
    @location(1) normal: vec4f,
    @location(2) motion: vec2f,
}

@fragment
fn wood(in: Corner) -> Output {
    let n = normalize(in.normal);
    return Output(vec4f(0.24, 0.15, 0.09, 0.82), vec4f(0.5 * n + 0.5, 0.), vec2f(0.));
}

@fragment
fn leaf(in: Corner) -> Output {
    if outside(in.uv) { discard; }
    // Leaves show both sides.
    let n = normalize(in.normal);
    let seen = select(-n, n, dot(n, eye.xyz - in.world) > 0.);
    // The colour of the picture in linear light, and the vein.
    let color = pow((vec3f(88., 134., 46.) / 255. + 0.055) / 1.055, vec3f(2.4));
    let vein = 1. + 0.35 * (1. - smoothstep(0., 0.06, abs(in.uv.x - 0.5)));
    return Output(vec4f(color * in.color * vein, 0.82), vec4f(0.5 * seen + 0.5, 0.6), vec2f(0.));
}

@fragment
fn leaf_shadow(in: Corner) {
    if outside(in.uv) { discard; }
}

fn outside(uv: vec2f) -> bool { return abs(uv.x - 0.5) > 0.42 * sin(3.14159265 * uv.y); }
