enable wgpu_ray_query;
// Correctness probe only. One AABB per occupied 4³ block, in fine-cell
// units. The second layer of rays stops at a synthetic opaque surface.
@group(0) @binding(0) var scene:acceleration_structure;
@group(0) @binding(1) var<storage,read> ids:array<u32>;
@group(0) @binding(2) var<storage,read> field:array<u32>;
@group(0) @binding(3) var<storage,read_write> depths:array<f32>;

// Match the splat experiment. Independent optical budgets let the query
// visit candidate blocks in any order, including back to front.
fn draw(key:u32)->f32 {
    let state=key*747796405u+2891336453u;
    let word=((state>>((state>>28u)+4u))^state)*277803737u;
    return (f32(((word>>22u)^word)>>9u)+0.5)/8388608.;
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
    let dims=vec3u(field[0],field[1],field[2]);
    if any(id.xy>=dims.xy){return;}
    let groups=dims/4u;
    let edge=bitcast<f32>(field[3]);
    let payload=4u+3u*groups.x*groups.y*groups.z;
    let eye=vec3f(vec2f(id.xy)+0.5,f32(dims.z)+1.);
    var best=1.+f32(select(dims.z,dims.z/2u,id.z==1u));
    var visibility_query:ray_query;
    rayQueryInitialize(&visibility_query,scene,RayDesc(0u,255u,0.,best,eye,vec3f(0.,0.,-1.)));
    while rayQueryProceed(&visibility_query) {
        let candidate=rayQueryGetCandidateIntersection(&visibility_query);
        let block=ids[candidate.primitive_index];
        let xy=block%(groups.x*groups.y);
        if xy!=id.x/4u+groups.x*(id.y/4u){continue;}
        let header=4u+3u*block;
        let first=field[header];
        for(var dz=0u;dz<4u;dz++){
            let z=3u-dz;
            let cell=id.x%4u+4u*(id.y%4u)+16u*z;
            let mask=field[header+cell/32u];
            let bit=1u<<(cell%32u);
            if (mask&bit)==0u {continue;}
            let rank=countOneBits(mask&(bit-1u))+select(0u,countOneBits(first),cell>=32u);
            let record=payload+5u*(field[header+2u]+rank);
            let rate=bitcast<f32>(field[record+4u]);
            let tau=-log(1.-draw(block*64u+cell));
            if tau>=edge*rate {continue;}
            let at=f32(dims.z-(block/(groups.x*groups.y)*4u+z))+tau/(edge*rate);
            if at<best {
                rayQueryGenerateIntersection(&visibility_query,at);
                best=at;
            }
            break;
        }
    }
    let hit=rayQueryGetCommittedIntersection(&visibility_query);
    depths[id.x+dims.x*(id.y+dims.y*id.z)]=select(0.,hit.t,hit.kind!=0u);
}
