// Leans trees back and forth. The app adds `RIDGE_LEAN`, how far that is per metre of height.
fn displace(world: vec3f, root: vec3f, time: f32) -> vec3f {
    let height = max(world.y - root.y, 0.);
    let phase = 0.31 * root.x + 0.17 * root.z;
    return vec3f(RIDGE_LEAN * height * sin(time + phase), 0., 0.);
}
