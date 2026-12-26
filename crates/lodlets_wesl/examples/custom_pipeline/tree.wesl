// The application owns the camera, tag storage and draw list. An orthographic
// camera makes projected size constant over the whole crown.
import lodlets::handoff::{sample_tag, volume_pixel, voxel_share};

struct Settings { pixels_per_unit: f32, authored_edge: f32, midpoint: f32, seed: u32, phase: u32 }
@group(0) @binding(5) var<uniform> camera: Settings;
@group(0) @binding(6) var<storage, read_write> output: vec2u;

@compute @workgroup_size(1)
fn choose() {
    let share = voxel_share(camera.pixels_per_unit * camera.authored_edge, camera.midpoint);
    output = vec2u(sample_tag(share, camera.seed), camera.phase);
}

// Read the result of the compute pass at a different binding in the draw.
@group(0) @binding(7) var<uniform> decision: vec2u;

struct Point {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) kind: u32,
}

@vertex
fn vertex(@location(0) p: vec4f) -> Point {
    return Point(vec4f(p.xyz, 1.), u32(p.w));
}

// Wood always draws. Test ownership before shading or rejecting a hit.
@fragment
fn triangles(p: Point) -> @location(0) vec4f {
    if p.kind == 0u { return vec4f(0.36, 0.18, 0.07, 1.); }
    if volume_pixel(p.pos.xy, decision.x, decision.y) { discard; }
    return vec4f(vec3f(0.32, 0.63, 0.16) * (0.54 + p.pos.z), 1.);
}

@fragment
fn voxels(p: Point) -> @location(0) vec4f {
    if !volume_pixel(p.pos.xy, decision.x, decision.y) { discard; }
    return vec4f(vec3f(0.05, 0.57, 0.42) * (0.54 + p.pos.z), 1.);
}
