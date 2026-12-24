// Grows a small tree straight into the buffers that Voxlets reads. Only the GPU knows how many
// triangles it made, because it leaves out some limbs and leaves at random.

// 48 bytes, as Voxlets expects: position, texture position, normal, then tangent. The tangent
// is only for normal maps, which this tree doesn't have.
struct Vertex { position: vec3f, u: f32, v_normal: vec4f, tangent: vec4f }

@group(0) @binding(0) var<storage, read_write> vertices: array<Vertex>;
// One for each triangle: 0 for wood or 1 for leaves.
@group(0) @binding(1) var<storage, read_write> materials: array<u32>;
@group(0) @binding(2) var<storage, read_write> triangle_count: u32;

const WOOD = 0u;
const LEAF = 1u;

var<private> made: u32;
var<private> state: u32 = 7u;

fn random() -> f32 {
    state = state * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32(((word >> 22u) ^ word) >> 8u) / 16777216.;
}

struct Corner { position: vec3f, normal: vec3f, uv: vec2f }

fn triangle(corners: array<Corner, 3>, material: u32) {
    // Never write past the end, whatever happens above.
    if 3u * made + 3u > arrayLength(&vertices) { return; }
    for (var k = 0u; k < 3u; k++) {
        let c = corners[k];
        vertices[3u * made + k] = Vertex(c.position, c.uv.x, vec4f(c.uv.y, c.normal), vec4f(0.));
    }
    materials[made] = material;
    made++;
}

fn quad(a: Corner, b: Corner, c: Corner, d: Corner, material: u32) {
    triangle(array<Corner, 3>(a, b, c), material);
    triangle(array<Corner, 3>(a, c, d), material);
}

// Two directions at right angles to another and to each other.
fn across(along: vec3f) -> mat2x3f {
    let up = select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(along.y) > 0.9);
    let side = normalize(cross(along, up));
    return mat2x3f(side, cross(along, side));
}

// A straight branch with six sides, thinner at its tip.
fn branch(foot: vec3f, tip: vec3f, width: f32) {
    let sides = across(normalize(tip - foot));
    for (var i = 0u; i < 6u; i++) {
        let a = 1.0471976 * f32(i);
        let b = 1.0471976 * f32(i + 1u);
        let n = sides * vec2f(cos(a), sin(a));
        let m = sides * vec2f(cos(b), sin(b));
        quad(
            Corner(foot + width * n, n, vec2f(0.)),
            Corner(foot + width * m, m, vec2f(0.)),
            Corner(tip + 0.4 * width * m, m, vec2f(0.)),
            Corner(tip + 0.4 * width * n, n, vec2f(0.)),
            WOOD,
        );
    }
}

fn leaf(at: vec3f, out: vec3f) {
    let along = normalize(out + 1.2 * (vec3f(random(), random(), random()) - 0.5));
    let sides = across(along);
    let turn = 6.2831853 * random();
    let x = 0.05 * (sides * vec2f(cos(turn), sin(turn)));
    let y = 0.14 * along;
    let n = normalize(cross(x, y));
    quad(
        Corner(at - x, n, vec2f(0., 1.)),
        Corner(at + x, n, vec2f(1., 1.)),
        Corner(at + x + y, n, vec2f(1., 0.)),
        Corner(at - x + y, n, vec2f(0., 0.)),
        LEAF,
    );
}

@compute @workgroup_size(1)
fn grow() {
    branch(vec3f(0.), vec3f(0., 3.2, 0.), 0.09);
    for (var i = 0u; i < 36u; i++) {
        if random() < 0.1 { continue; }
        // Limbs go round the trunk. The highest are the shortest.
        let height = 0.9 + 2.2 * f32(i) / 36.;
        let turn = 2.4 * f32(i) + random();
        let foot = vec3f(0., height, 0.);
        let out = vec3f(cos(turn), 0.5, sin(turn));
        let tip = foot + (1.5 - 0.38 * height) * out;
        branch(foot, tip, 0.022);

        for (var k = 0u; k < 6u; k++) {
            let start = mix(foot, tip, 0.35 + 0.11 * f32(k));
            let away = normalize(out + 1.8 * (vec3f(random(), random(), random()) - 0.5));
            let end = start + 0.4 * away;
            branch(start, end, 0.008);
            for (var j = 0u; j < 12u; j++) {
                if random() < 0.8 { leaf(mix(start, end, 0.2 + 0.8 * random()), away); }
            }
        }
    }
    triangle_count = made;
}
