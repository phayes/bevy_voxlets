// Moves trees in the wind.
struct Wind {
    // The time in seconds, now and in the last frame.
    time: f32,
    last_time: f32,
}

@group(3) @binding(1) var<uniform> wind: Wind;

// How far wind moves a point at some time. Never more than `SWAY` in `app.rs`. Pass where the
// point is without wind, and where the tree stands.
//
// This may only depend on the position, the time and the tree. Otherwise cracks could open
// between neighbouring triangles.
fn sway(world: vec3f, root: vec3f, time: f32) -> vec3f {
    let height = clamp((world.y - root.y) / 5., 0., 1.);
    let gust = 0.6 + 0.4 * sin(1.3 * time + 0.4 * root.x + 0.3 * root.z);
    let bend = 0.35 * gust * height * height * vec3f(0.8, 0., 0.6);
    let flutter = 0.025 * height * sin(vec3f(5., 6., 7.) * time + 8. * world.zxy);
    return bend + flutter;
}
