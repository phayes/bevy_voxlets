// Offline probe. One invocation per region. Coverage comes directly from
// reverse depth, independently of albedo, TAA and the sky background.
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var sun0: texture_depth_2d;
@group(0) @binding(3) var sun1: texture_depth_2d;
@group(0) @binding(4) var<storage,read_write> samples: array<vec2f>;
const TILE = CAMERA_TILE;
@compute @workgroup_size(8,8)
fn probe(@builtin(global_invocation_id) id: vec3u) {
    if all(id.xy < vec2u(16)) {
        let base = vec2i(textureDimensions(depth)/2u) + (vec2i(id.xy)-8)*TILE;
        var region = vec2f(0.);
        for(var y=0;y<TILE;y++){
            for(var x=0;x<TILE;x++){
                let p = base+vec2i(x,y);
                let hit = textureLoad(depth,p,0)>0.;
                let rgb = textureLoad(hdr,p,0).rgb;
                region += vec2f(select(0.,1.,hit),dot(rgb,vec3f(0.2126,0.7152,0.0722)));
            }
        }
        samples[id.x+16u*id.y]=region/f32(TILE*TILE);
    }
    // 1024² cascades divided into 8² tiles. Keep the two views separate.
    var occupied=vec2f(0.);
    for(var y=0;y<8;y++){
        for(var x=0;x<8;x++){
            let p=vec2i(id.xy)*8+vec2i(x,y);
            occupied += vec2f(select(0.,1.,textureLoad(sun0,p,0)>0.),
                select(0.,1.,textureLoad(sun1,p,0)>0.));
        }
    }
    samples[256u+id.x+128u*id.y]=occupied/64.;
}
