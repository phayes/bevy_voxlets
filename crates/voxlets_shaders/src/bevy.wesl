// Bevy's G-buffer.

// Locations match the order of Bevy's G-buffer targets.
struct Output {
    @location(2) g: vec4u,
    @location(3) route: u32,
    @location(0) normal: vec4f,
    @location(1) motion: vec2f,
}
// The same, for a shader that chooses its own depth.
struct DepthOutput {
    @builtin(frag_depth) z:f32, @location(2) g:vec4u,
    @location(3) route:u32, @location(0) n:vec4f, @location(1) motion:vec2f,
}
// The same, for a pass that leaves depth and motion alone.
struct SurfaceOutput {
    @location(2) g:vec4u, @location(3) route:u32, @location(0) n:vec4f,
}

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
