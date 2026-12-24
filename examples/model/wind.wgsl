// Says how far the wind moves a point. The app adds `HEIGHT`, the height of the model.
fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
    let height = clamp((world.y - root.y) / HEIGHT, 0., 1.);
    let gust = 0.6 + 0.4 * sin(1.3 * time + 0.4 * root.x + 0.3 * root.z);
    let bend = 0.03 * gust * height * height * vec3f(0.8, 0., 0.6);
    let flutter = 0.002 * height * sin(vec3f(5., 6., 7.) * time + 40. / HEIGHT * world.zxy);
    return HEIGHT * (bend + flutter);
}
