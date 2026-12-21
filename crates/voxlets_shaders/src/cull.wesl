import package::scene::{View, Instance};

// Current-frame reverse-Z hierarchy. Each 64x64 parent stores the
// furthest opaque depth of its 8x8 children, with zero for uncovered sky.
@group(0) @binding(0) var<uniform> view:View;
@group(0) @binding(1) var depth:texture_depth_2d;
@group(0) @binding(2) var<storage,read_write> pyramid:array<f32>;
@group(0) @binding(3) var<storage,read> items:array<Instance>;
@group(0) @binding(4) var<storage,read_write> visible:array<vec2u>;
struct Indirect { vertices:u32, count:atomic<u32>, first:u32, base:u32 }
@group(0) @binding(5) var<storage,read_write> args:Indirect;

var<workgroup> parent_min:atomic<u32>;
@compute @workgroup_size(8,8)
fn reduce(@builtin(workgroup_id) parent:vec3u,@builtin(global_invocation_id) tid:vec3u,
          @builtin(local_invocation_index) lane:u32) {
    if lane==0u { atomicStore(&parent_min,bitcast<u32>(1.)); }
    workgroupBarrier();
    let shape=(vec2u(view.viewport.zw)+63u)/64u;
    let p=parent.x+shape.x*parent.y;
    let tile=tid.xy*8u;
    var z=1.;
    if all(tile<vec2u(view.viewport.zw)){
        let start=vec2u(view.viewport.xy)+tile;
        let end=min(start+8u,vec2u(view.viewport.xy+view.viewport.zw));
        for(var y=start.y;y<end.y;y++){
            for(var x=start.x;x<end.x;x++){
                z=min(z,textureLoad(depth,vec2i(i32(x),i32(y)),0));
            }
        }
    }
    pyramid[p*65u+1u+lane]=z;
    atomicMin(&parent_min,bitcast<u32>(z));
    workgroupBarrier();
    if lane==0u{pyramid[p*65u]=bitcast<f32>(atomicLoad(&parent_min));}
}

@compute @workgroup_size(8,8)
fn compact(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) child:vec3u,
           @builtin(local_invocation_index) lane:u32){
    let id=group.x;
    let item=items[id];
    let size=view.viewport.zw;
    let low=vec2u(floor(max(vec2f(0.),vec2f(1.+item.rect.x,1.-item.rect.w)*size/16.)));
    let high=vec2u(ceil(vec2f(1.+item.rect.z,1.-item.rect.y)*size/16.));
    let m=view.clip*item.model;
    let extent=vec3f(item.dims)*(0.5*item.edge);
    let c=m*vec4f(item.lower+extent,1.);
    let r=abs(m[0])*extent.x+abs(m[1])*extent.y+abs(m[2])*extent.z;
    // Bound the nearest corner conservatively, including near-plane crossings.
    let nearest=select(1.,(c.z+r.z)/max(1e-6,c.w-r.w)+0.00001,c.w-r.w>1e-5);
    let shape=(vec2u(size)+63u)/64u;
    for(var y=low.y/8u;y<min(shape.y,(high.y+7u)/8u);y++){
        for(var x=low.x/8u;x<min(shape.x,(high.x+7u)/8u);x++){
            let p=(x+shape.x*y)*65u;
            if pyramid[p]>nearest {continue;}
            let tile=vec2u(x,y)*8u+child.xy;
            if any(tile<low)||any(tile>=high)||pyramid[p+1u+lane]>nearest {continue;}
            let slot=atomicAdd(&args.count,1u);
            visible[slot]=vec2u(id,tile.x|(tile.y<<16u));
        }
    }
}
