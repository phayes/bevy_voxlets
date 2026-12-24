@group(0) @binding(0) var depths:texture_depth_multisampled_2d;
@group(0) @binding(1) var<storage,read_write> values:array<u32>;
@compute @workgroup_size(8,8)
fn inspect(@builtin(global_invocation_id) id:vec3u){
    let wh=textureDimensions(depths);
    if any(id.xy>=wh){return;}
    var sum=vec2f();
    for(var lane=0;lane<4;lane++){
        let z=textureLoad(depths,vec2i(id.xy),lane);
        if z<1. {sum+=vec2f((z-0.5)*199.9,1.);}
    }
    values[id.x+wh.x*id.y]=pack2x16float(0.25*sum);
}
