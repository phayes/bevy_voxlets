// Draws whole triangles the ordinary way, with the same light as the example.
struct Place { world: mat4x4f, normals: mat4x4f }

@group(0) @binding(0) var<uniform> clip_from_world: mat4x4f;
@group(0) @binding(1) var<storage, read> places: array<Place>;

struct Corner { @builtin(position) at: vec4f, @location(0) normal: vec3f }

@vertex
fn corner(
    @builtin(instance_index) instance: u32, @location(0) position: vec3f, @location(1) normal: vec3f,
) -> Corner {
    let place = places[instance];
    let turned = normalize((place.normals * vec4f(normal, 0.)).xyz);
    return Corner(clip_from_world * place.world * vec4f(position, 1.), turned);
}

@fragment
fn color(in: Corner) -> @location(0) vec4f {
    let light = max(dot(normalize(in.normal), normalize(vec3f(0.4, 0.8, 0.5))), 0.);
    return vec4f(vec3f(0.8, 0.35, 0.12) * (0.15 + 0.85 * light), 1.);
}
