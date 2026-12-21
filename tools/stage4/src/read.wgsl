// Capture after Bevy TAA and before tonemapping. No readback during timed frames.
@group(0) @binding(0) var hdr:texture_2d<f32>;
@group(0) @binding(1) var aux:texture_2d<f32>;
@group(0) @binding(2) var z:texture_depth_2d;
@group(0) @binding(3) var motion:texture_2d<f32>;
@group(0) @binding(4) var route:texture_2d<u32>;
@group(0) @binding(5) var g:texture_2d<u32>;
@group(0) @binding(6) var shadow:texture_depth_2d;
@group(0) @binding(7) var<storage,read_write> dump:array<vec4f>;
struct Matrices {head:array<mat4x4f,6>,inverse:mat4x4f}
@group(0) @binding(8) var<uniform> camera:Matrices;
@compute @workgroup_size(8,8)
fn read_frame(@builtin(global_invocation_id) id:vec3u) {
    let size=textureDimensions(hdr);
    let lsize=textureDimensions(shadow);
    let a=id.xy;
    if all(a<size) {
        let index=3u*(a.x+a.y*size.x);
        let p=vec2i(a);
        let s=textureLoad(aux,p,0);
        let depth=textureLoad(z,p,0);
        let uv=(vec2f(a)+0.5)/vec2f(size);
        let clip=vec4f((uv-0.5)*vec2f(2.,-2.),depth,1.);
        let eye=camera.inverse*clip;
        let dist=select(0.,length(eye.xyz)/eye.w,depth>0.);
        dump[index]=vec4f(textureLoad(hdr,p,0).xyz,s.x);
        dump[index+1u]=vec4f(s.yzw,dist);
        dump[index+2u]=vec4f(textureLoad(motion,p,0).xy,f32(textureLoad(route,p,0).x),f32(textureLoad(g,p,0).w>>24u));
    }
    if all(a<lsize) {
        dump[3u*size.x*size.y+a.x+a.y*lsize.x]=vec4f(textureLoad(shadow,vec2i(a),0),0.,0.,0.);
    }
}
@compute @workgroup_size(1) fn marker(){dump[0]=dump[0]*0.25+textureLoad(hdr,vec2i(0),0);}
