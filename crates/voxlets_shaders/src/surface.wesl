// Packs a direction the way Bevy's deferred lighting reads it.
fn oct(n:vec3f)->u32{
    let a=n.xy/dot(abs(n),vec3f(1.));
    let b=(1.-abs(a.yx))*select(vec2f(-1.),vec2f(1.),a>=vec2f(0.));
    let v=vec2u(round((select(a,b,n.z<0.)*0.5+0.5)*4095.));
    return v.x|(v.y<<12u);
}
// Returns the G-buffer's words for a surface with a linear colour. `fixed` holds the two
// that are the same everywhere.
fn gbuffer(color:vec3f,n:vec3f,fixed:vec2u)->vec4u{
    return vec4u(pack4x8unorm(vec4f(pow(color,vec3f(1./2.2)),0.82)),fixed,oct(n)|(6u<<24u));
}
// Colours that tell meshlets, voxels and far meshes apart, also for most colour-blind people.
const MESHLET_PAINT=vec3f(0.9,0.3,0.02);
const VOXEL_PAINT=vec3f(0.03,0.25,0.85);
const FAR_PAINT=vec3f(0.85,0.12,0.5);
// Replaces a linear colour, but keeps some of its light and dark patches.
fn painted(color:vec3f,paint:vec3f)->vec3f{
    let bright=max(color.x,max(color.y,color.z));
    return paint*(0.3+0.7*sqrt(clamp(bright,0.,1.)));
}
fn screen(p:vec4f)->vec2f{return p.xy/p.w*vec2f(0.5,-0.5)+0.5;}
