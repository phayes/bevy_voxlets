import nibe_gpu::bits::rank::mask_rank_u64;
import nibe_gpu::math::integer::wide::U64;
// A workgroup traces stratified rays through one candidate cell. BVH links
// are relative to each mesh root, so placements share their triangle data.
import nibe_gpu::spatial::bvh::{BvhNode, bvh_view, bvh_overlap, bvh_overlap_step};
@if(voxlet_ray) import nibe_gpu::spatial::bvh::{BvhCursor, bvh_cursor, bvh_step};
@if(!voxlet_ray) import nibe_gpu::spatial::bvh::{bvh_ray, bvh_ray_step, bvh_ray_accept};
import nibe_gpu::geom::box::Box_3d_f32;
@if(voxlet_ray) import nibe_gpu::geom::box::box_ray_interval_conservative_3d;
import nibe_gpu::geom::triangle::triangle_ray_intersection;
import package::half::pack_nearest;

struct Params {
    lower: vec3f, edge: f32,
    dims: vec3u, root: u32,
    count: u32, samples: u32, seed: u32, directional: u32,
    // The first cell or block for this dispatch, and how many it covers.
    start: u32, batch: u32,
}
struct Instance { inv: mat4x4f, base: u32, count: u32, pad: u32, force_scalar: u32 }
struct Vertex { p: vec3f, u: f32, v_n: vec4f, t: vec4f }
struct Surface { base: u32, width: u32, height: u32, flags: u32, cutoff: f32, a: u32, b: u32, c: u32 }
struct Texel { rgba: vec4f, normal: vec3f, pad: f32 }
struct Cell { rgb: u32, ab: u32, ce: u32, fg: u32, k: u32, z: u32 }
@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage,read> nodes: array<BvhNode>;
@group(0) @binding(2) var<storage,read> instances: array<Instance>;
@group(0) @binding(3) var<storage,read> vertices: array<Vertex>;
@group(0) @binding(4) var<storage,read> faces: array<vec4u>;
@group(0) @binding(5) var<storage,read> surfaces: array<Surface>;
@group(0) @binding(6) var<storage,read> texels: array<Texel>;
@group(0) @binding(7) var<storage,read> active_cells: array<u32>;
@group(0) @binding(8) var<storage,read_write> cells: array<Cell>;

// Texture edges clamp (0), repeat (1) or mirror (2). Flags store the choice
// across from bit 2 and down from bit 4.
fn edges(m:Surface)->vec2u {return (vec2u(m.flags)>>vec2u(2u,4u))&vec2u(3u);}
fn wrap(i:i32,size:i32,edge:u32)->i32 {
    if edge==1u {return ((i%size)+size)%size;}
    if edge==2u {
        let k=((i%(2*size))+2*size)%(2*size);
        return min(k,2*size-1-k);
    }
    return clamp(i,0,size-1);
}
// Move a position to the first copy of the texture. Mirroring repeats every two.
fn place(uv:f32,edge:u32)->f32 {
    if edge==1u {return uv-floor(uv);}
    if edge==2u {return uv-2.*floor(0.5*uv);}
    return clamp(uv,0.,1.);
}
fn load(m:Surface,p:vec2i)->Texel {
    let edge=edges(m);
    let x=wrap(p.x,i32(m.width),edge.x);
    let y=wrap(p.y,i32(m.height),edge.y);
    return texels[m.base+u32(y)*m.width+u32(x)];
}
fn blend(a:Texel,b:Texel,t:f32)->Texel {
    return Texel(mix(a.rgba,b.rgba,t),mix(a.normal,b.normal,t),0.);
}
fn texel(m:Surface,uv:vec2f)->Texel {
    let edge=edges(m);
    let st=vec2f(place(uv.x,edge.x),place(uv.y,edge.y))*vec2f(f32(m.width),f32(m.height));
    if (m.flags&2u)==0u {return load(m,vec2i(st));}
    let p=st-0.5;
    let base=vec2i(floor(p));
    let f=fract(p);
    let a=blend(load(m,base),load(m,base+vec2i(1,0)),f.x);
    let b=blend(load(m,base+vec2i(0,1)),load(m,base+vec2i(1,1)),f.x);
    return blend(a,b,f.y);
}
struct Hit { color:vec3f, weight:f32, normal:vec3f, directional:u32 }
fn unit_or(n:vec3f,fallback:vec3f)->vec3f {
    if dot(n,n)>1e-20 {return normalize(n);}
    return fallback;
}

// One conservative BVH overlap per cell. Reuse short face lists for all
// 3*N*N rays. Overflow falls back to the original per-ray BVH, so storage
// and per-ray work stay bounded even on heavily instanced geometry.
// The host specializes both passes with the same scratch capacity.
@id(0) override CAP:u32=32u;
fn bin_width()->u32 {return 2u+2u*CAP;}
@group(0) @binding(9) var<storage,read_write> bins: array<u32>;
fn cell_lower(id:u32)->vec3f {
    let b=id/64u;
    let dims=cfg.dims/4u;
    let block=vec3u(b%dims.x,b/dims.x%dims.y,b/dims.x/dims.y);
    let coords=block*4u+vec3u(id%4u,id/4u%4u,id/16u%4u);
    return cfg.lower+vec3f(coords)*cfg.edge;
}

// Include both faces of a cube. Account for the origin + edge evaluation and
// the affine transformation in the intersection path.
fn cube_pad(low:vec3f,edge:f32)->vec3f {return (abs(low)+edge+1.)*0.000002;}
fn cube(low:vec3f,edge:f32)->Box_3d_f32 {
    let pad=cube_pad(low,edge);
    return Box_3d_f32(low-pad,low+edge+pad);
}
// The box around a cube in a placement's own coordinates.
fn local_cube(item:Instance,low:vec3f,edge:f32)->Box_3d_f32 {
    let centre=(item.inv*vec4f(low+0.5*edge,1.)).xyz;
    let axes=mat3x3f(abs(item.inv[0].xyz),abs(item.inv[1].xyz),abs(item.inv[2].xyz));
    let extent=axes*(vec3f(edge*0.5)+cube_pad(low,edge)*4.)+(abs(item.inv[3].xyz)+1.)*0.000008;
    return Box_3d_f32(centre-extent,centre+extent);
}

// Returns whether any triangle's box overlaps a cube.
fn touches(low:vec3f,edge:f32)->bool {
    var scene=bvh_overlap(bvh_view(cfg.root,cfg.count),cube(low,edge));
    while !scene.cursor.done {
        if !bvh_overlap_step(&scene,nodes[scene.cursor.index]) {continue;}
        let item=instances[scene.id];
        var mesh=bvh_overlap(bvh_view(item.base,item.count),local_cube(item,low,edge));
        while !mesh.cursor.done {
            if bvh_overlap_step(&mesh,nodes[mesh.cursor.index]) {return true;}
        }
    }
    return false;
}

// Three words for each block: a bit for each cell that may hold something, then
// how many bits are set. Start with all zeros.
@group(0) @binding(13) var<storage,read_write> marked:array<u32>;

// Most blocks are empty, so test whole blocks first. Sets the third word of the
// blocks that `mark` should look at.
@compute @workgroup_size(64)
fn mark_blocks(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=cfg.batch {return;}
    let block=cfg.start+id.x;
    if touches(cell_lower(64u*block),4.*cfg.edge) {marked[3u*block+2u]=1u;}
}

// Each workgroup takes one block.
var<workgroup> mask:array<atomic<u32>,2>;
var<workgroup> near:u32;
@compute @workgroup_size(64)
fn mark(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let block=cfg.start+group.x;
    if lane==0u {near=marked[3u*block+2u];}
    if workgroupUniformLoad(&near)==0u {return;}
    if touches(cell_lower(64u*block+lane),cfg.edge) {atomicOr(&mask[lane/32u],1u<<(lane%32u));}
    workgroupBarrier();
    if lane!=0u {return;}
    let low=atomicLoad(&mask[0]);
    let high=atomicLoad(&mask[1]);
    marked[3u*block]=low;
    marked[3u*block+1u]=high;
    marked[3u*block+2u]=countOneBits(low)+countOneBits(high);
}

@compute @workgroup_size(64)
fn prepare_cells(@builtin(global_invocation_id) tid:vec3u) {
    if tid.x>=cfg.batch {return;}
    let id=active_cells[cfg.start+tid.x];
    let base=tid.x*bin_width();
    bins[base]=id;
    let low=cell_lower(id);
    var count=0u;
    var scene=bvh_overlap(bvh_view(cfg.root,cfg.count),cube(low,cfg.edge));
    while !scene.cursor.done {
        if !bvh_overlap_step(&scene,nodes[scene.cursor.index]) {continue;}
        let item=instances[scene.id];
        var mesh=bvh_overlap(bvh_view(item.base,item.count),local_cube(item,low,cfg.edge));
        while !mesh.cursor.done {
            if !bvh_overlap_step(&mesh,nodes[mesh.cursor.index]) {continue;}
            if count==CAP {
                bins[base+1u]=CAP+1u;
                return;
            }
            let at=base+2u+2u*count;
            bins[at]=scene.id;
            bins[at+1u]=mesh.id;
            count++;
        }
    }
    bins[base+1u]=count;
}

struct Closest { result:Hit, depth:f32, winner:vec2u }
fn consider(best:ptr<function,Closest>,origin:vec3f,dir:vec3f,reversed:bool,length:f32,item:Instance,placement:u32,triangle:u32)->bool {
    let face=faces[triangle];
    let a=vertices[face.x];
    let b=vertices[face.y];
    let c=vertices[face.z];
    let hit=triangle_ray_intersection(a.p,b.p,c.p,origin,dir,0.,(*best).depth);
    if !hit.hit || hit.t==select(length,0.,reversed) {return false;}
    if hit.t==(*best).depth && (placement>(*best).winner.x || (placement==(*best).winner.x && triangle>=(*best).winner.y)) {return false;}
    let m=surfaces[face.w];
    // Mirroring a placement doesn't change which side of its surfaces shows.
    if (m.flags&1u)==0u && !hit.front {return false;}
    let w=hit.weights;
    let v_n=a.v_n*w.x+b.v_n*w.y+c.v_n*w.z;
    let sample=texel(m,vec2f(dot(vec3f(a.u,b.u,c.u),w),v_n.x));
    // A rejected texel must not shorten the intersection interval.
    if sample.rgba.a<m.cutoff {return false;}
    let geometric=normalize(cross(b.p-a.p,c.p-a.p));
    var n=unit_or(v_n.yzw,geometric);
    let t=a.t*w.x+b.t*w.y+c.t*w.z;
    let tangent=t.xyz-n*dot(t.xyz,n);
    if dot(sample.normal,sample.normal)>0. && dot(tangent,tangent)>1e-20 {
        let x=normalize(tangent);
        let y=cross(n,x)*select(-1.,1.,t.w>=0.);
        n=unit_or(mat3x3f(x,y,n)*sample.normal,n);
    }
    let inv=mat3x3f(item.inv[0].xyz,item.inv[1].xyz,item.inv[2].xyz);
    let g=normalize(geometric*inv);
    (*best).result=Hit(sample.rgba.xyz,1./dot(abs(g),vec3f(1.)),normalize(n*inv),1u-item.force_scalar);
    (*best).winner=vec2u(placement,triangle);
    (*best).depth=hit.t;
    return true;
}
fn trace(o:vec3f,d:vec3f,reversed:bool,base:u32)->Hit {
    var best:Closest;
    best.depth=cfg.edge;
    best.winner=vec2u(0xffffffffu);
    let count=active_cells[base+1u];
    if count<=CAP {
        for(var i=0u;i<count;i++){
            let at=base+2u+2u*i;
            let placement=active_cells[at];
            let item=instances[placement];
            let origin=(item.inv*vec4f(o,1.)).xyz;
            let dir=(item.inv*vec4f(d,0.)).xyz;
            _ = consider(&best,origin,dir,reversed,cfg.edge,item,placement,active_cells[at+1u]);
        }
        return best.result;
    }
    return closest(o,d,reversed,cfg.edge).result;
}

@if(voxlet_ray) @group(0) @binding(12) var scene_rays:acceleration_structure;

// Skip transparent areas and back faces of one-sided surfaces as the GPU
// reports hits. The GPU accepts opaque, two-sided hits automatically, so
// check the final hit too.
@if(voxlet_ray)
fn closest(o:vec3f,d:vec3f,reversed:bool,len:f32)->Closest {
    var best:Closest;
    best.depth=len;
    best.winner=vec2u(0xffffffffu);
    var query:ray_query;
    rayQueryInitialize(&query,scene_rays,RayDesc(0u,255u,0.,len,o,d));
    while rayQueryProceed(&query) {
        let found=rayQueryGetCandidateIntersection(&query);
        let id=vec2u(found.instance_index,found.instance_custom_data+found.primitive_index);
        if consider_at(&best,o,d,reversed,len,id) {rayQueryConfirmIntersection(&query);}
    }
    let hit=rayQueryGetCommittedIntersection(&query);
    if hit.kind==RAY_QUERY_INTERSECTION_NONE {return best;}
    let id=vec2u(hit.instance_index,hit.instance_custom_data+hit.primitive_index);
    if all(id==best.winner) || consider_at(&best,o,d,reversed,len,id) {return best;}
    // Near an edge, the shader may reject the GPU's hit. Repeat the search
    // in the shader to find any triangle the ray would otherwise miss.
    return walk(o,d,reversed,len);
}
@if(voxlet_ray)
fn consider_at(best:ptr<function,Closest>,o:vec3f,d:vec3f,reversed:bool,len:f32,id:vec2u)->bool {
    let item=instances[id.x];
    let origin=(item.inv*vec4f(o,1.)).xyz;
    let dir=(item.inv*vec4f(d,0.)).xyz;
    return consider(best,origin,dir,reversed,len,item,id.x,id.y);
}
// Finds the closest hit if the shader rejects the GPU's result. Reserving
// space for `bvh_ray` slowed the whole shader, even on rays that skipped
// this fallback. Each cursor needs only 32 bytes.
@if(voxlet_ray)
fn walk(o:vec3f,d:vec3f,reversed:bool,len:f32)->Closest {
    var best:Closest;
    best.depth=len;
    best.winner=vec2u(0xffffffffu);
    var scene=bvh_cursor(bvh_view(cfg.root,cfg.count));
    while !scene.done {
        if !walk_step(&scene,o,d,len,best.depth) {continue;}
        let item=instances[scene.id];
        let origin=(item.inv*vec4f(o,1.)).xyz;
        let dir=(item.inv*vec4f(d,0.)).xyz;
        var mesh=bvh_cursor(bvh_view(item.base,item.count));
        while !mesh.done {
            if !walk_step(&mesh,origin,dir,len,best.depth) {continue;}
            _ = consider(&best,origin,dir,reversed,len,item,scene.id,mesh.id);
        }
    }
    return best;
}
// Returns true when `at` holds a candidate ID. Keep `len` fixed so the
// nearer child stays first as `depth` narrows the search.
@if(voxlet_ray)
fn walk_step(at:ptr<function,BvhCursor>,origin:vec3f,dir:vec3f,len:f32,depth:f32)->bool {
    let node=nodes[(*at).index];
    let a=box_ray_interval_conservative_3d(Box_3d_f32(node.left_low,node.left_high),origin,dir,0.,len);
    let b=box_ray_interval_conservative_3d(Box_3d_f32(node.right_low,node.right_high),origin,dir,0.,len);
    return bvh_step(at,node,a.x<=min(a.y,depth),b.x<=min(b.y,depth),b.x<a.x);
}

@if(!voxlet_ray)
fn closest(o:vec3f,d:vec3f,reversed:bool,len:f32)->Closest {
    var best:Closest;
    best.depth=len;
    best.winner=vec2u(0xffffffffu);
    var scene=bvh_ray(bvh_view(cfg.root,cfg.count),o,d,0.,best.depth);
    while !scene.cursor.done {
        if !bvh_ray_step(&scene,nodes[scene.cursor.index]) {continue;}
        let item=instances[scene.id];
        let origin=(item.inv*vec4f(o,1.)).xyz;
        let dir=(item.inv*vec4f(d,0.)).xyz;
        var mesh=bvh_ray(bvh_view(item.base,item.count),origin,dir,0.,best.depth);
        while !mesh.cursor.done {
            if !bvh_ray_step(&mesh,nodes[mesh.cursor.index]) {continue;}
            if consider(&best,origin,dir,reversed,len,item,scene.id,mesh.id) {
                // Preserve ordering against the original interval while
                // pruning farther boxes after a confirmed surface hit.
                _ = bvh_ray_accept(&mesh,best.depth);
                _ = bvh_ray_accept(&scene,best.depth);
            }
        }
    }
    return best;
}

fn jitter(key:u32)->f32 {
    var x=key;
    x=(x^(x>>16u))*0x7feb352du;
    x=(x^(x>>15u))*0x846ca68bu;
    x=x^(x>>16u);
    return (f32(x&65535u)+0.5)/65536.;
}
struct Accum { hits:vec3u, weight:f32, color:vec3f, diag:vec3f, off:vec3f, directional:u32 }
var<workgroup> sums: array<Accum,64>;
fn rate(n:u32,total:u32)->f32 {
    if n==0u {return 0.;}
    return -log(max(f32(total-n),0.5)/f32(total))/cfg.edge;
}
fn encode(s:Accum,trials:u32)->Cell {
    var result:Cell;
    if s.weight<=0. {return result;}
    let diag=s.diag/s.weight+0.005;
    let off=s.off/s.weight;
    let a=sqrt(diag.x);
    let b=off.x/a;
    let c=off.y/a;
    let e=sqrt(max(diag.y-b*b,0.00001));
    let f=(off.z-c*b)/e;
    let g=sqrt(max(diag.z-c*c-f*f,0.00001));
    result.rgb=pack4x8unorm(vec4f(s.color/s.weight,0.));
    result.ab=pack_nearest(vec2f(a,b));
    result.ce=pack_nearest(vec2f(c,e));
    result.fg=pack_nearest(vec2f(f,g));
    if cfg.directional!=0u {
        var rates:vec3f;
        if s.directional!=0u {
            rates=vec3f(rate(s.hits.x,trials),rate(s.hits.y,trials),rate(s.hits.z,trials));
        } else {
            rates=vec3f(rate(s.hits.x+s.hits.y+s.hits.z,trials*3u));
        }
        result.k=pack_nearest(rates.xy);
        result.z=pack_nearest(vec2f(rates.z,0.));
    } else {
        result.k=bitcast<u32>(rate(s.hits.x+s.hits.y+s.hits.z,trials*3u));
    }
    return result;
}
@compute @workgroup_size(64)
fn bake(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=active_cells[group.x*bin_width()];
    let lower=cell_lower(id);
    let trials=cfg.samples*cfg.samples;
    var sum:Accum;
    // At 8 strata per axis, keep forward and reverse rays in separate
    // groups of 32 lanes. Restore the original reduction order below.
    let offset=select(lane,((lane&31u)<<1u)|(lane>>5u),trials==64u);
    for(var i=offset;i<3u*trials;i+=64u) {
        let key=cfg.seed^(id*0x9e3779b9u)^(i*0x85ebca6bu);
        let axis=i/trials;
        let reversed=(i%trials)%2u!=0u;
        let u=(f32(i%cfg.samples)+jitter(key))/f32(cfg.samples);
        let v=(f32(i%trials/cfg.samples)+jitter(key^0x71ad81d1u))/f32(cfg.samples);
        // Build the ray's direction and starting point as whole vectors because
        // Direct3D's FXC compiler rejects writes like d[axis] when the axis varies.
        let along=vec3u(0u,1u,2u)==vec3u(axis);
        let next=vec3u(0u,1u,2u)==vec3u((axis+1u)%3u);
        let d=select(vec3f(0.),vec3f(select(1.,-1.,reversed)),along);
        let p=select(select(vec3f(v),vec3f(u),next),vec3f(select(0.,1.,reversed)),along);
        let hit=trace(lower+p*cfg.edge,d,reversed,group.x*bin_width());
        if hit.weight>0. {
            sum.hits+=vec3u(along);
            sum.directional|=hit.directional;
            sum.weight+=hit.weight;
            sum.color+=hit.color*hit.weight;
            let n=hit.normal;
            sum.diag+=n*n*hit.weight;
            sum.off+=n.xxy*n.yzz*hit.weight;
        }
    }
    sums[offset]=sum;
    for(var width=32u;width>0u;width/=2u) {
        workgroupBarrier();
        if lane<width {
            let other=sums[lane+width];
            sums[lane].hits+=other.hits;
            sums[lane].directional|=other.directional;
            sums[lane].weight+=other.weight;
            sums[lane].color+=other.color;
            sums[lane].diag+=other.diag;
            sums[lane].off+=other.off;
        }
    }
    if lane==0u { cells[cfg.start+group.x]=encode(sums[0],trials); }
}

// The two sparse fields use the same encoding as the runtime. Only the
// trailer after the parent records is writable. Each workgroup owns one
// parent block and traces the same 6 x 64 oblique rays as the CPU scorer.
@group(0) @binding(10) var<storage,read> child_words:array<u32>;
@group(0) @binding(11) var<storage,read_write> parent_words:array<u32>;
var<workgroup> costs:array<vec2f,384>;
var<workgroup> presence:u32;

fn read_word(parent:bool,i:u32)->u32 {
    if parent {return parent_words[i];}
    return child_words[i];
}
fn cell_rate(parent:bool,pos:vec3u,dim:vec3u,d:vec3f)->f32 {
    let blocks=dim/4u;
    let b=pos/4u;
    let header=3u*(b.x+blocks.x*(b.y+blocks.y*b.z));
    let local=pos%4u;
    let bit=local.x+4u*local.y+16u*local.z;
    let mask=vec2u(read_word(parent,header),read_word(parent,header+1u));
    let rank=mask_rank_u64(U64(mask),bit);
    if !rank.present {return 0.;}
    let start=3u*blocks.x*blocks.y*blocks.z;
    let k=start+(5u+cfg.directional)*(read_word(parent,header+2u)+rank.rank)+4u;
    let rate=read_word(parent,k);
    if cfg.directional==0u {return bitcast<f32>(rate);}
    let all_rates=vec3f(unpack2x16float(rate),unpack2x16float(read_word(parent,k+1u)).x);
    return length(d*all_rates);
}

// Integrate exactly to the half chord and full chord in a single walk.
// Every scoring direction has three nonzero components.
fn visibility(parent:bool,o:vec3f,d:vec3f,len:f32)->vec2f {
    let dims=select(cfg.dims,((cfg.dims+7u)/8u)*4u,parent);
    let h=select(cfg.edge,2.*cfg.edge,parent);
    let start=(o-cfg.lower)/h;
    let delta=d*(len/h);
    let positive=d>vec3f(0.);
    let ahead=select(vec3i(0),vec3i(1),positive);
    var cell=vec3i(floor(start));
    var t=0.;
    var tau=vec2f(0.);
    for(var step=0u;step<28u;step++){
        let face=(vec3f(cell+ahead)-start)/delta;
        let next=min(1.,min(face.x,min(face.y,face.z)));
        if next>t {
            let c=vec3u(clamp(cell,vec3i(0),vec3i(dims)-1));
            let k=cell_rate(parent,c,dims,d);
            tau+=k*len*vec2f(min(next,0.5)-min(t,0.5),next-t);
        }
        if next>=1. {break;}
        cell+=select(vec3i(0),2*ahead-1,face<=vec3f(next));
        t=max(t,next);
    }
    return exp(-tau);
}

const PROBES=array<vec3f,6>(
    vec3f(1.,0.23,-0.15),vec3f(-0.18,1.,0.37),vec3f(-0.31,0.19,1.),
    vec3f(-1.,-0.74,0.41),vec3f(0.54,-1.,-0.68),vec3f(0.71,0.55,-1.));
@compute @workgroup_size(64)
fn calibrate(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=cfg.start+group.x;
    let b=(cfg.dims+7u)/8u;
    let lo=8u*vec3u(id%b.x,id/b.x%b.y,id/(b.x*b.y));
    let offset=arrayLength(&parent_words)-b.x*b.y*b.z+id;
    if lane==0u {
        let bits=parent_words[3u*id]|parent_words[3u*id+1u];
        var fine=0u;
        for(var k=0u;k<8u;k++){
            let q=lo/4u+vec3u(k&1u,(k>>1u)&1u,k>>2u);
            let blocks=cfg.dims/4u;
            if all(q<blocks) {
                let h=3u*(q.x+blocks.x*(q.y+blocks.y*q.z));
                fine|=child_words[h]|child_words[h+1u];
            }
        }
        presence=u32(fine!=0u)+u32(bits!=0u);
    }
    let both=workgroupUniformLoad(&presence);
    if both!=2u {
        if lane==0u {parent_words[offset]=select(0u,0x7f7fffffu,both==1u);}
        return;
    }
    let lower=cfg.lower+vec3f(lo)*cfg.edge;
    let size=vec3f(min(vec3u(8u),cfg.dims-lo))*cfg.edge;
    for(var k=0u;k<6u;k++){
        let d=normalize(PROBES[k]);
        var uv=vec3f(0.5);
        uv[(k+1u)%3u]=(f32(lane%8u)+0.37)/8.;
        uv[(k+2u)%3u]=(f32(lane/8u)+0.61)/8.;
        let p=uv*size;
        let a=-p/d;
        let z=(size-p)/d;
        let near=min(a,z);
        let far=max(a,z);
        let t=max(near.x,max(near.y,near.z));
        let len=min(far.x,min(far.y,far.z))-t;
        let o=lower+(p+d*t);
        let depth=closest(o,d,false,len).depth;
        let truth=select(vec2f(0.),vec2f(1.),vec2f(depth)>=vec2f(len*0.5,len));
        let f=visibility(false,o,d,len);
        let c=visibility(true,o,d,len);
        let error=(c-truth)*(c-truth)-(f-truth)*(f-truth);
        costs[64u*k+lane]=vec2f(error.x+error.y,dot(abs(c-f),vec2f(1.)));
    }
    workgroupBarrier();
    if lane==0u {
        var total=0.;
        var worst=0.;
        for(var k=0u;k<6u;k++){
            var loss=vec2f(0.);
            for(var j=0u;j<64u;j++){loss+=costs[64u*k+j];}
            let value=(max(0.,loss.x)+0.25*loss.y)/128.;
            worst=max(worst,value);
            total+=value;
        }
        parent_words[offset]=bitcast<u32>(0.5*(worst+total/6.));
    }
}
