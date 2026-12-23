// Draws a picture at half its size, to fill the next smaller copy of a texture.
@group(0) @binding(0) var picture: texture_2d<f32>;

@vertex
fn cover(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2. * corner - 1., 0., 1.);
}

// How much each of three neighbouring pixels counts towards pixel `at` of the smaller
// picture. An odd side has one pixel too many, so its pixels are shared out evenly.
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

// Average by opacity, so holes don't darken the edges around them.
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

// Copies the picture at its own size, to change its format.
@fragment
fn same(@builtin(position) place: vec4f) -> @location(0) vec4f {
    return textureLoad(picture, vec2i(place.xy), 0);
}
