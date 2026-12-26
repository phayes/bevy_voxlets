// Camera rays and random material samples for far mesh previews and deferred rendering.
import lodlets::voxlets::{key,draw};
import nibe_gpu::rand::sample::cosine_hemisphere_direction;
import nibe_gpu::transforms::frame::orthonormal_basis;

struct Params {
    clip_from_field:mat4x4f, field_from_clip:mat4x4f,
    viewport:vec4f, // x, y, width and height in physical pixels
    grid:vec4f, // edge, depth, then near and far depths in normalized device coordinates
    sun:vec4f, // toward the sun in field space, ambient fraction
    sampling:vec4u, // phase, pixel shift, reserved
}
@group(0) @binding(0) var<uniform> params:Params;

struct EyeRay { start:vec3f, direction:vec3f, stop:f32 }
fn eye_ray(pixel:vec2f)->EyeRay {
    let ndc=((pixel-params.viewport.xy)/params.viewport.zw-0.5)*vec2f(2.,-2.);
    let a=params.field_from_clip*vec4f(ndc,params.grid.z,1.);
    let b=params.field_from_clip*vec4f(ndc,params.grid.w,1.);
    let start=a.xyz/a.w;
    // With an infinite far plane and reversed depth, b.w is zero and b.xyz is a direction.
    let span=b.xyz-start*b.w;
    var stop=1e30;
    if b.w>0. {stop=length(span)/b.w;}
    return EyeRay(start,normalize(span),stop);
}
fn sample_seed(pixel:vec2f,salt:u32)->u32 {
    return key(pixel,params.sampling.y,salt)^(params.sampling.x*0x9e3779b9u);
}
fn threshold(seed:u32,lane:u32)->f32 {
    return fract(draw(seed)+0.25*f32(lane));
}

// Sample a visible normal around the packed axis. At full spread all orientations are
// equally likely before accounting for the view. Keep some spread even for flat surfaces
// so a ray parallel to the surface still gives a valid direction.
public fn visible_normal(packed:u32, toward_eye:vec3f, seed:u32, lane:u32)->vec3f {
    let a=f32(packed&63u)/63.-0.5;
    let b=f32((packed>>6u)&63u)/63.-0.5;
    let xy=vec2f(a+b,a-b);
    let n=normalize(vec3f(xy,max(0.,1.-abs(xy.x)-abs(xy.y))));
    let r=max(f32(packed>>12u)/45.,0.0001);
    let k=sqrt(1.-2.*r)-sqrt(r);
    let eye=normalize(sqrt(r)*toward_eye+n*(k*dot(n,toward_eye)));
    let uv=vec2f(draw(seed^0x723de134u),draw(seed^0xe729ab11u));
    let offset=vec2f(0.5*f32(lane&1u),0.25*f32(lane));
    let v=orthonormal_basis(eye)*cosine_hemisphere_direction(fract(uv+offset));
    return normalize(sqrt(r)*v+n*(k*dot(n,v)));
}
