// A 1D workgroup addresses one 8x8 tile. The same source is linked
// with and without Nibe's subgroup implementation.
public import workgroup::context::WORKGROUP_SIZE;
import workgroup::context::WorkgroupContext;
import nibe_gpu::collectives::allocate::allocate_ranges;
import package::paint::{pair_pixel,report_pairs,planes,plane,heads,requests,emit_request,emit_merge};
import package::proxy_bake::g;

var<workgroup> start:vec2u;

@compute @workgroup_size(WORKGROUP_SIZE)
fn reserve(ctx:WorkgroupContext,@builtin(workgroup_id) tile:vec3u){
    enqueue(ctx,tile,false);
}
@compute @workgroup_size(WORKGROUP_SIZE)
fn reduced(ctx:WorkgroupContext,@builtin(workgroup_id) tile:vec3u){
    enqueue(ctx,tile,true);
}
fn enqueue(ctx:WorkgroupContext,tile:vec3u,reduce_counts:bool){
    let pos=tile.xy*8u+vec2u(ctx.index%8u,ctx.index/8u);
    plane=planes[tile.z];
    let counts=pair_pixel(vec3u(pos,tile.z));
    if reduce_counts {
        // Naga 30 rejects the arena pointer in reduce_sum_vec4u.
        // allocate_ranges also returns the workgroup sum. Pack three
        // 0..64 counters and one 0..1024 count in independent bit fields.
        let packed=counts.x|(counts.y<<7u)|(counts.z<<14u)|(counts.w<<21u);
        let total=allocate_ranges(packed,ctx).total;
        let totals=vec4u(total&127u,(total>>7u)&127u,(total>>14u)&127u,total>>21u);
        if ctx.index==0u {report_pairs(totals);}
    }else{
        report_pairs(counts);
    }
    let local=requests(vec3u(pos,tile.z),true);
    // Pack two independent prefix sums. The low half has at most
    // 64*4 requests and the high half at most 64*16 intervals.
    let slots=allocate_ranges(local.count+(local.segments<<16u),ctx);
    if ctx.index==0u {
        var base=vec2u();
        if slots.total!=0u {
            base.x=atomicAdd(&heads[0],slots.total&65535u);
            base.y=atomicAdd(&heads[1],slots.total>>16u);
        }
        start=base;
    }
    let base=workgroupUniformLoad(&start)+vec2u(slots.offset&65535u,slots.offset>>16u);
    emit_merge(local.px,local.segments,base.y);
    for(var j=0u;j<local.count;j++){
        let key=local.keys[j];
        emit_request(base.x+j,16u*local.px+(key&15u),g.first+(key>>4u),tile.z);
    }
}
