// Draw voxels in camera and shadow views, into Bevy's G-buffer.
import package::bevy::{DepthOutput, SurfaceOutput, gbuffer};
import lodlets_core::scene::{Instance, PAINTED_VOXELS};
import lodlets_core::surface::{painted, VOXEL_PAINT};
import package::tiles::{bins, TILE, bucket, candidate, tile_grid};
import voxlets::voxel_view::{full_bounds, local_ray, motion, trace, view, world};
import voxlets::voxels::{EMPTY, Events, Hit, PACKED, Ray, items, owns, sample_key, sample_normal, walk, word};
@if(voxlet_counts) import voxlets::voxels::{record, visits};

// Each draw uses a list of indices into `items`. The first word gives the list offset.
@if(voxlet_model) @group(0) @binding(18) var<storage,read> lists:array<u32>;
@if(voxlet_model) @group(0) @binding(19) var<uniform> list_start:vec4u;

@group(0) @binding(4) var previous_depth:texture_depth_2d;

struct Vertex {
    @builtin(position) p:vec4f,
    @location(0) @interpolate(flat) id:u32,
    @location(1) @interpolate(flat) index:u32,
}
fn quad(r:vec4f,i:u32)->vec4f {
    let corner=array<vec2f,6>(vec2f(0.,0.),vec2f(1.,0.),vec2f(0.,1.),vec2f(0.,1.),vec2f(1.,0.),vec2f(1.,1.));
    return vec4f(mix(r.xy,r.zw,corner[i]),0.,1.);
}
@vertex fn bounds(@builtin(vertex_index) i:u32,@builtin(instance_index) id:u32)->Vertex {
    return Vertex(quad(items[id].rect,i),id,0u);
}
@if(voxlet_model) @vertex
fn model_bounds(@builtin(vertex_index) i:u32,@builtin(instance_index) n:u32)->Vertex {
    let id=lists[list_start.x+n];
    return Vertex(quad(items[id].rect,i),id,0u);
}
fn shade(item:Instance,hit:Hit,seed:u32,field:u32)->DepthOutput {
    @if(voxlet_counts && !voxlet_index) record(hit);
    if hit.offset==EMPTY {discard;}
    let pos=item.model*vec4f(hit.pos,1.);
    let clip=view.clip*pos;
    if clip.z<0. || clip.z>clip.w {discard;}
    let velocity=motion(item,hit,pos);
    let surface=material(item,hit,seed,field);
    return DepthOutput(clip.z/clip.w,surface.g,surface.route,surface.n,velocity);
}
fn material(item:Instance,hit:Hit,seed:u32,field:u32)->SurfaceOutput {
    var flags=0u;
    if PACKED { flags=word(field); }
    let n=sample_normal(hit,item,seed,flags,0u);
    let color=select(hit.offset,field+1u,PACKED&&(flags&1u)!=0u);
    var base=unpack4x8unorm(word(color)).xyz;
    @if(voxlet_model) if (item.flags&PAINTED_VOXELS)!=0u {base=painted(base,VOXEL_PAINT);}
    return SurfaceOutput(gbuffer(base,n,item.material),1u,vec4f(n*0.5+0.5,1.));
}
@fragment fn camera(v:Vertex)->DepthOutput {
    let item=items[v.id];
    if !owns(item,v.p.xy,item.phase) {discard;}
    let seed=sample_key(item,v.p.xy,false);
    return shade(item,trace(v.id,item,v.p.xy,seed,0.,0u),seed,0u);
}
@fragment fn clipped(v:Vertex)->DepthOutput {
    let item=items[v.id];
    if !owns(item,v.p.xy,item.phase) {discard;}
    let seed=sample_key(item,v.p.xy,false);
    let stop_z=textureLoad(previous_depth,vec2i(v.p.xy),0);
    return shade(item,trace(v.id,item,v.p.xy,seed,stop_z,0u),seed,0u);
}
@fragment fn shadow(v:Vertex)->@builtin(frag_depth) f32 {
    let item=items[v.id];
    if !owns(item,v.p.xy,0u) {discard;}
    let hit=trace(v.id,item,v.p.xy,sample_key(item,v.p.xy,true),0.,0u);
    return light_depth(item,hit);
}
fn light_depth(item:Instance,hit:Hit)->f32 {
    @if(voxlet_counts && !voxlet_index) record(hit);
    if hit.offset==EMPTY {discard;}
    let clip=view.clip*item.model*vec4f(hit.pos,1.);
    if clip.z<0. || clip.z>clip.w {discard;}
    return clip.z/clip.w;
}
// Include shadow casters between the light and its near plane, as for meshlets.
@if(voxlet_model) @fragment
fn model_shadow(v:Vertex)->@builtin(frag_depth) f32 {
    let item=items[v.id];
    if !owns(item,v.p.xy,0u) {discard;}
    let start=world(v.p.xy,max(1.,item.nearest));
    let along=world(v.p.xy,0.25)-start;
    let ray=Ray((item.inv*vec4f(start,1.)).xyz,normalize((item.inv*vec4f(along,0.)).xyz));
    var unused:Events;
    let bounds=full_bounds(item,v.p.xy,ray,0.);
    let hit=walk(v.id,item,ray,bounds,sample_key(item,v.p.xy,true),0u,false,&unused);
    if hit.offset==EMPTY {discard;}
    let clip=view.clip*item.model*vec4f(hit.pos,1.);
    if clip.z<0. {discard;}
    return min(clip.z/clip.w,1.);
}

// The ray path uses compact active tiles. GPU lists keep one bucket
// per screen tile, with a per-instance overflow path in the same draw.
@if(voxlet_index) @group(0) @binding(9) var<storage,read> index_words:array<u32>;
@if(voxlet_ray) @group(0) @binding(10) var boxes:acceleration_structure;

@if(voxlet_ray) @vertex
fn scene_bounds(@builtin(vertex_index) i:u32,@builtin(instance_index) slot:u32)->Vertex {
    let header=index_words[0]+slot;
    let xy=index_words[header];
    let start=16.*vec2f(vec2u(xy&65535u,xy>>16u));
    let top=start/view.viewport.zw;
    let bottom=min((start+16.)/view.viewport.zw,vec2f(1.));
    let r=vec4f(top.x,1.-bottom.y,bottom.x,1.-top.y)*2.-1.;
    return Vertex(quad(r,i),0u,0u);
}

@if(voxlet_index && !voxlet_ray) @vertex
fn scene_bounds(@builtin(vertex_index) i:u32,@builtin(instance_index) slot:u32)->Vertex {
    let skip=Vertex(vec4f(2.,2.,2.,1.),0u,0u);
    if bins[0]!=0u {
        if slot>=arrayLength(&items) {return skip;}
        return Vertex(quad(items[slot].rect,i),slot,EMPTY);
    }
    let size=vec2u(view.viewport.zw);
    let shape=tile_grid(size);
    if slot>=shape.x*shape.y {return skip;}
    let tile=vec2u(slot%shape.x,slot/shape.x);
    let k=bucket(tile,size);
    if bins[k]==0u {return skip;}
    let a=vec2f(tile*TILE)/view.viewport.zw;
    let b=vec2f(min((tile+1u)*TILE,size))/view.viewport.zw;
    return Vertex(quad(vec4f(a.x,1.-b.y,b.x,1.-a.y)*2.-1.,i),k,bins[k]);
}

@if(voxlet_index) struct Winner { id:u32, seed:u32, z:f32, hit:Hit }

// Recreate the original draw even if candidates arrive out of order. A
// gap in this object leaves the previous limit untouched. The final depth
// test also resolves contacts within the opaque clipping margin.
@if(voxlet_index)
fn candidate_hit(id:u32,p:vec2f,light:bool,limit:f32)->Winner {
    let item=items[id];
    let phase=select(item.phase,0u,light);
    let miss=Winner(EMPTY,0u,limit,Hit(vec3f(0.),EMPTY,vec3f(0.)));
    if !owns(item,p,phase){return miss;}
    let seed=sample_key(item,p,light);
    let hit=trace(id,item,p,seed,limit,index_words[1u+id]);
    @if(voxlet_counts) {
        record(hit);
        visits=vec4u(0u);
    }
    if hit.offset==EMPTY {return miss;}
    let pos=item.model*vec4f(hit.pos,1.);
    let clip=view.clip*pos;
    if clip.w<=0. || clip.z<0. || clip.z>clip.w {return miss;}
    let z=clip.z/clip.w;
    if z<limit {return miss;}
    return Winner(id,seed,z,hit);
}

// The compute pass appends eight words (16x16 bits) per instance to the
// field offsets. Unmasked lists keep their original allocation and bindings.
@if(voxlet_index && !voxlet_ray) @id(4) override PROJECTED_MASKS:bool=false;
@if(voxlet_index && !voxlet_ray)
fn projected(id:u32,r:vec4f,ndc:vec2f)->bool {
    let p=vec2u(clamp((ndc-r.xy)*16./(r.zw-r.xy),vec2f(0.),vec2f(15.)));
    let bit=p.x+p.y*16u;
    let base=1u+arrayLength(&items)+id*8u;
    return (index_words[base+bit/32u]&(1u<<(bit%32u)))!=0u;
}

@if(voxlet_index)
fn nearest(v:Vertex,light:bool,stop:f32)->Winner {
    let p=v.p.xy;
    var best=Winner(EMPTY,0u,stop,Hit(vec3f(0.),EMPTY,vec3f(0.)));
    @if(voxlet_ray) {
        let origin=world(p,1.);
        let direction=normalize(world(p,0.25)-origin);
        var t_max=1e30;
        if stop>0. {
            let distance=length(world(p,stop)-origin);
            t_max=distance+max(0.0001,distance*0.00002);
        }
        var visibility_query:ray_query;
        rayQueryInitialize(&visibility_query,boxes,RayDesc(0u,255u,0.,t_max,origin,direction));
        while rayQueryProceed(&visibility_query) {
            let box_hit=rayQueryGetCandidateIntersection(&visibility_query);
            let id=box_hit.instance_index;
            let next=candidate_hit(id,p,light,best.z);
            if next.id==EMPTY {continue;}
            let pos=(items[id].model*vec4f(next.hit.pos,1.)).xyz;
            let t=dot(pos-origin,direction);
            if t>=0. && t<t_max {
                rayQueryGenerateIntersection(&visibility_query,t);
                t_max=t;
                best=next;
            }
        }
    }
    @if(!voxlet_ray) {
        let fallback=v.index==EMPTY;
        let count=select(v.index,1u,fallback);
        let ndc=((p-view.viewport.xy)/view.viewport.zw-0.5)*vec2f(2.,-2.);
        var node=0u;
        if !fallback {node=bins[v.id+1u];}
        for(var j=0u;j<count;j++){
            var id=v.id;
            if !fallback {id=candidate(v.id,j,&node);}
            if items[id].nearest<best.z {continue;}
            let r=items[id].rect;
            if any(ndc<r.xy)||any(ndc>r.zw) {continue;}
            if PROJECTED_MASKS && !projected(id,r,ndc) {continue;}
            let next=candidate_hit(id,p,light,best.z);
            if next.id!=EMPTY && (best.id==EMPTY || next.z>best.z || id>best.id) {best=next;}
        }
    }
    return best;
}
@if(voxlet_index) @fragment fn scene_camera(v:Vertex)->DepthOutput {
    let winner=nearest(v,false,textureLoad(previous_depth,vec2i(v.p.xy),0));
    if winner.id==EMPTY {discard;}
    return shade(items[winner.id],winner.hit,winner.seed,index_words[1u+winner.id]);
}
@if(voxlet_index) @fragment fn scene_shadow(v:Vertex)->@builtin(frag_depth) f32 {
    let winner=nearest(v,true,0.);
    if winner.id==EMPTY {discard;}
    return light_depth(items[winner.id],winner.hit);
}

@if(voxlet_index) @fragment fn unclipped_scene_camera(v:Vertex)->DepthOutput {
    let winner=nearest(v,false,0.);
    if winner.id==EMPTY {discard;}
    return shade(items[winner.id],winner.hit,winner.seed,index_words[1u+winner.id]);
}

// This pass owns the live depth test, including the per-instance fallback
// on tile pool exhaustion. Zero is a miss even if the first record wins.
@if(voxlet_index && !voxlet_ray) struct Visible {
    @builtin(frag_depth) z:f32, @location(0) record:vec2u, @location(1) velocity:vec2f,
}
@if(voxlet_index && !voxlet_ray)
fn visibility(v:Vertex,stop:f32)->Visible {
    let w=nearest(v,false,stop);
    if w.id==EMPTY {discard;}
    // Preserve motion at Bevy's RG16Float precision while we have the
    // original hit. Reconstructing the point later changes small velocities.
    let item=items[w.id];
    let pos=item.model*vec4f(w.hit.pos,1.);
    let clip=view.clip*pos;
    return Visible(clip.z/clip.w,vec2u(w.id+1u,w.hit.offset),motion(item,w.hit,pos));
}
@if(voxlet_index && !voxlet_ray) @fragment fn clipped_visibility(v:Vertex)->Visible {
    return visibility(v,textureLoad(previous_depth,vec2i(v.p.xy),0));
}
@if(voxlet_index && !voxlet_ray) @fragment fn scene_visibility(v:Vertex)->Visible {
    return visibility(v,0.);
}

@if(voxlet_index && !voxlet_ray) @group(0) @binding(13) var visible:texture_2d<u32>;
@if(voxlet_index && !voxlet_ray) @vertex
fn resolve_bounds(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
    return quad(vec4f(-1.,-1.,1.,1.),i);
}
@if(voxlet_index && !voxlet_ray) @fragment
fn resolve_visible(@builtin(position) p:vec4f)->SurfaceOutput {
    let w=textureLoad(visible,vec2i(p.xy),0);
    if w.x==0u {discard;}
    let id=w.x-1u;
    let item=items[id];
    // Only the incident direction and record address enter the material.
    let hit=Hit(vec3f(0.),w.y,local_ray(item,p.xy).d);
    return material(item,hit,sample_key(item,p.xy,false),index_words[1u+id]);
}
