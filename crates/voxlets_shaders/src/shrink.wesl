// Halve the texture dimensions for the next mip level.
@group(0) @binding(0) var picture: texture_2d<f32>;

@vertex
fn cover(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2. * corner - 1., 0., 1.);
}

// Weights for up to three source pixels along one axis. When the size is odd,
// share boundary pixels between neighbours so the last row or column still contributes.
fn shares(at: i32, size: i32) -> vec3f {
    if size == 1 { return vec3f(1., 0., 0.); }
    if size % 2 == 0 { return vec3f(0.5, 0.5, 0.); }
    let middle = size / 2;
    return vec3f(f32(middle - at), f32(middle), f32(at + 1)) / f32(size);
}

struct Average { plain: vec4f, weighted: vec3f }
fn average(place: vec4f) -> Average {
    let size = vec2i(textureDimensions(picture));
    let at = vec2i(place.xy);
    let across = shares(at.x, size.x);
    let down = shares(at.y, size.y);
    var sum: Average;
    for (var k = 0; k < 9; k++) {
        let step = vec2i(k % 3, k / 3);
        let share = across[step.x] * down[step.y];
        let c = textureLoad(picture, min(2 * at + step, size - 1), 0);
        sum.plain += share * c;
        sum.weighted += share * c.a * c.rgb;
    }
    return sum;
}

// Weight colours by opacity so transparent pixels don't darken cutout edges.
@fragment
fn colors(@builtin(position) place: vec4f) -> @location(0) vec4f {
    let sum = average(place);
    if sum.plain.a > 0. { return vec4f(sum.weighted / sum.plain.a, sum.plain.a); }
    return sum.plain;
}

@fragment
fn values(@builtin(position) place: vec4f) -> @location(0) vec4f {
    return average(place).plain;
}

// Convert the texture format without resizing.
@fragment
fn same(@builtin(position) place: vec4f) -> @location(0) vec4f {
    return textureLoad(picture, vec2i(place.xy), 0);
}
