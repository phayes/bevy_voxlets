@group(0) @binding(0) var z:texture_depth_2d;
@group(0) @binding(1) var motion:texture_2d<f32>;
@group(0) @binding(2) var route:texture_2d<u32>;
@group(0) @binding(3) var g:texture_2d<u32>;
@group(0) @binding(4) var shadow:texture_depth_2d;
@group(0) @binding(5) var<storage,read_write> dump:array<vec4u>;
@group(0) @binding(6) var normals:texture_2d<f32>;
@compute @workgroup_size(8,8)
fn read_frame(@builtin(global_invocation_id) id:vec3u) {
    let size=textureDimensions(z);
    let p=vec2i(id.xy);
    let at=4u*(id.x+id.y*size.x);
    dump[at]=bitcast<vec4u>(vec4f(textureLoad(z,p,0),textureLoad(motion,p,0).xy,f32(textureLoad(route,p,0).x)));
    dump[at+1u]=bitcast<vec4u>(vec4f(textureLoad(shadow,p,0),f32(textureLoad(g,p,0).w>>24u),unpack4x8unorm(textureLoad(g,p,0).x).x,select(-1.,unpack4x8unorm(textureLoad(g,p,0).x).y,all(textureLoad(g,p,0).yz==vec2u(0u,0x00ff004du)))));
    // Preserve all deferred and normal bits for pass-to-pass comparisons.
    dump[at+2u]=textureLoad(g,p,0);
    dump[at+3u]=bitcast<vec4u>(textureLoad(normals,p,0));
}
