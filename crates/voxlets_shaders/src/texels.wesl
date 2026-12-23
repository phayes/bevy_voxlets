// Combines a material's colour and normal maps into the texels that the baker reads.
struct Params {
    color: vec4f,
    size: vec2u,
    // Position of the first texel in the output.
    base: u32,
    flags: u32,
    // Which smaller copy to read from each map.
    levels: vec2i,
    // What each map shows past its edges, across and down: 0 for its last pixel, 1 for
    // the picture again and 2 for a mirrored picture.
    wrap: vec2u,
    normal_scale: f32,
}
const HAS_COLOR: u32 = 1u;
const HAS_NORMAL: u32 = 2u;
const SMOOTH: u32 = 4u;

struct Texel { rgba: vec4f, normal: vec3f, pad: f32 }
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var colors: texture_2d<f32>;
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> texels: array<Texel>;

fn edge(i: i32, size: i32, wrap: u32) -> i32 {
    if wrap == 1u { return ((i % size) + size) % size; }
    if wrap == 2u {
        let k = ((i % (2 * size)) + 2 * size) % (2 * size);
        return min(k, 2 * size - 1 - k);
    }
    return clamp(i, 0, size - 1);
}
fn load(map: texture_2d<f32>, at: vec2i, size: vec2i, level: i32) -> vec4f {
    let place = vec2i(edge(at.x, size.x, params.wrap.x), edge(at.y, size.y, params.wrap.y));
    return textureLoad(map, place, level);
}
// Reads a map at a pixel of the output, stretching it if it's smaller.
fn read(map: texture_2d<f32>, at: vec2u, level: i32) -> vec4f {
    let size = vec2i(textureDimensions(map, level));
    if all(size == vec2i(params.size)) { return textureLoad(map, vec2i(at), level); }
    let p = (vec2f(at) + 0.5) / vec2f(params.size) * vec2f(size);
    if (params.flags & SMOOTH) == 0u { return load(map, vec2i(p), size, level); }
    let q = p - 0.5;
    let base = vec2i(floor(q));
    let t = q - floor(q);
    let a = load(map, base, size, level);
    let b = load(map, base + vec2i(1, 0), size, level);
    let c = load(map, base + vec2i(0, 1), size, level);
    let d = load(map, base + vec2i(1, 1), size, level);
    // Written so that equal colours stay exactly equal.
    let top = a + (b - a) * t.x;
    let bottom = c + (d - c) * t.x;
    return top + (bottom - top) * t.y;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= params.size) { return; }
    var rgba = vec4f(1.);
    if (params.flags & HAS_COLOR) != 0u {
        rgba = clamp(read(colors, id.xy, params.levels.x), vec4f(0.), vec4f(1.));
    }
    var normal = vec3f(0.);
    if (params.flags & HAS_NORMAL) != 0u {
        let n = 2. * read(normals, id.xy, params.levels.y).xyz - 1.;
        normal = n * vec3f(params.normal_scale, params.normal_scale, 1.);
    }
    texels[params.base + id.y * params.size.x + id.x] = Texel(rgba * params.color, normal, 0.);
}
