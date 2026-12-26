import lodlets::voxlets::{Ray, trace};
@group(2) @binding(5) var<storage,read> packed_data: array<u32>;

@fragment fn pixel() -> @location(0) u32 {
    let ray = Ray(vec3f(0.5, 0.5, -1.), vec3f(0., 0., 1.));
    return trace(&packed_data, false, vec3f(), 1., vec3u(4u), 0u, 0u, ray, 8., 7u).offset;
}
