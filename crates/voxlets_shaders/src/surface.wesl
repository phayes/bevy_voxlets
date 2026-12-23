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
fn screen(p:vec4f)->vec2f{return p.xy/p.w*vec2f(0.5,-0.5)+0.5;}
