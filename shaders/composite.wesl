// Bevy draws other shadows separately. Match the Rust layout of lodlets::draw::Shift to locate
// each model shadow in the stored layer and convert its depth to the current map's range.
struct Shift { texels: vec2i, scale: f32, add: f32 }
@group(0) @binding(0) var layer:texture_depth_2d;
@group(0) @binding(1) var<uniform> shift:Shift;

@vertex fn triangle(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
    return vec4f(vec2f(f32(i&1u),f32(i>>1u))*4.-1.,0.,1.);
}
@fragment fn composite(@builtin(position) pos:vec4f)->@builtin(frag_depth) f32 {
    let stored = textureLoad(layer, vec2i(pos.xy) + shift.texels, 0);
    if stored == 0. {discard;}
    return clamp(stored * shift.scale + shift.add, 0., 1.);
}
