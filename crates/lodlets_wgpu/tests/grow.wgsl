// Grows a small tree. Only the GPU knows how many triangles it made, because some
// twigs and leaves are left out at random. Wood is material 0 and leaves are material 1.
struct Vertex { position: vec3f, u: f32, v_normal: vec4f, tangent: vec4f }

@group(0) @binding(0) var<storage, read_write> vertices: array<Vertex>;
@group(0) @binding(1) var<storage, read_write> materials: array<u32>;
// The arguments of an indirect draw. The first is the vertex count.
@group(0) @binding(2) var<storage, read_write> draw: array<u32>;

var<private> made: u32;
var<private> state: u32 = 7u;

fn random() -> f32 {
    state = state * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32((word >> 22u) ^ word) / 4294967296.;
}

struct Corner { position: vec3f, normal: vec3f, uv: vec2f }

fn triangle(corners: array<Corner, 3>, material: u32) {
    if 3u * made + 3u > arrayLength(&vertices) { return; }
    for (var k = 0u; k < 3u; k++) {
        let c = corners[k];
        // Leave rubbish where the material has no use for a value.
        let rubbish = f32(3u * made + k);
        let uv = select(vec2f(rubbish), c.uv, material == 1u);
        vertices[3u * made + k] = Vertex(
            c.position, uv.x, vec4f(uv.y, c.normal), vec4f(rubbish)
        );
    }
    materials[made] = material;
    made++;
}
fn quad(a: Corner, b: Corner, c: Corner, d: Corner, material: u32) {
    triangle(array<Corner, 3>(a, b, c), material);
    triangle(array<Corner, 3>(a, c, d), material);
}

// A straight tapered branch with six flat sides joined smoothly.
fn branch(foot: vec3f, tip: vec3f, width: f32) {
    let along = normalize(tip - foot);
    let across = normalize(cross(along, select(vec3f(0., 1., 0.), vec3f(1., 0., 0.), abs(along.y) > 0.9)));
    let other = cross(along, across);
    var ring: array<vec3f, 6>;
    for (var i = 0u; i < 6u; i++) {
        let angle = f32(i) * 1.0471976;
        ring[i] = cos(angle) * across + sin(angle) * other;
    }
    for (var i = 0u; i < 6u; i++) {
        let n = ring[i];
        let m = ring[(i + 1u) % 6u];
        quad(
            Corner(foot + width * n, n, vec2f(0.)),
            Corner(foot + width * m, m, vec2f(0.)),
            Corner(tip + 0.4 * width * m, m, vec2f(0.)),
            Corner(tip + 0.4 * width * n, n, vec2f(0.)),
            0u
        );
    }
}

fn leaf(at: vec3f) {
    let angle = 6.2831853 * random();
    let x = 0.12 * vec3f(cos(angle), 0.3, sin(angle));
    let y = 0.12 * vec3f(-0.2, 1., 0.1);
    let n = normalize(cross(x, y));
    quad(
        Corner(at - x, n, vec2f(0., 1.)),
        Corner(at + x, n, vec2f(1., 1.)),
        Corner(at + x + 2. * y, n, vec2f(1., 0.)),
        Corner(at - x + 2. * y, n, vec2f(0., 0.)),
        1u
    );
}

@compute @workgroup_size(1)
fn grow() {
    branch(vec3f(0.), vec3f(0., 3., 0.), 0.12);
    for (var i = 0u; i < 24u; i++) {
        let height = 1. + 2. * random();
        let angle = 6.2831853 * random();
        let foot = vec3f(0., height, 0.);
        let tip = foot + vec3f(cos(angle), 0.4, sin(angle)) * (1.4 - 0.35 * height);
        if random() < 0.2 { continue; }
        branch(foot, tip, 0.03);
        for (var k = 0u; k < 16u; k++) {
            let at = mix(foot, tip, 0.3 + 0.7 * random());
            if random() < 0.7 { leaf(at); }
        }
    }
    draw[0] = 3u * made;
    draw[1] = 1u;
    draw[2] = 0u;
    draw[3] = 0u;
}
