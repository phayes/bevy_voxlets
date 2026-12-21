// Compose only voxel hits. Bevy refreshes the other casters independently.
@group(0) @binding(0) var layer:texture_depth_2d;

@vertex fn triangle(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
    return vec4f(vec2f(f32(i&1u),f32(i>>1u))*4.-1.,0.,1.);
}
@fragment fn composite(@builtin(position) pos:vec4f)->@builtin(frag_depth) f32 {
    let depth = textureLoad(layer, vec2i(pos.xy), 0);
    if depth == 0. {discard;}
    return depth;
}
