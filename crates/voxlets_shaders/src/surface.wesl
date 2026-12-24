// Encode a surface normal in the two 12-bit components Bevy expects for deferred lighting.
fn oct(n:vec3f)->u32{
    let a=n.xy/dot(abs(n),vec3f(1.));
    let b=(1.-abs(a.yx))*select(vec2f(-1.),vec2f(1.),a>=vec2f(0.));
    let v=vec2u(round((select(a,b,n.z<0.)*0.5+0.5)*4095.));
    return v.x|(v.y<<12u);
}
// Pass linear RGB, the surface normal and the two G-buffer words shared by all surfaces.
fn gbuffer(color:vec3f,n:vec3f,fixed:vec2u)->vec4u{
    return vec4u(pack4x8unorm(vec4f(pow(color,vec3f(1./2.2)),0.82)),fixed,oct(n)|(6u<<24u));
}
// Debug colours distinguish meshlets, voxels and far meshes.
const MESHLET_PAINT=vec3f(0.9,0.3,0.02);
const VOXEL_PAINT=vec3f(0.03,0.25,0.85);
const FAR_PAINT=vec3f(0.85,0.12,0.5);
// Keep some of the original brightness so surface detail shows through the debug colour.
fn painted(color:vec3f,paint:vec3f)->vec3f{
    let bright=max(color.x,max(color.y,color.z));
    return paint*(0.3+0.7*sqrt(clamp(bright,0.,1.)));
}
fn screen(p:vec4f)->vec2f{return p.xy/p.w*vec2f(0.5,-0.5)+0.5;}
