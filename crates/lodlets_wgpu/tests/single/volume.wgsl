// Draws the triangles that the voxels come from, with the same light as the example.
@group(0) @binding(0) var<uniform> clip_from_world: mat4x4f;
@group(0) @binding(1) var<uniform> eye: vec4f;

struct Corner {
    @builtin(position) at: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
}

@vertex
fn corner(@location(0) position: vec3f, @location(1) normal: vec3f) -> Corner {
    return Corner(clip_from_world * vec4f(position, 1.), position, normal);
}

@fragment
fn color(in: Corner) -> @location(0) vec4f {
    // Leaves show both sides.
    let n = normalize(in.normal);
    let seen = select(-n, n, dot(n, eye.xyz - in.world) > 0.);
    let light = max(dot(seen, normalize(vec3f(0.4, 0.8, 0.5))), 0.);
    return vec4f(vec3f(0.16, 0.42, 0.08) * (0.15 + 0.85 * light), 1.);
}
