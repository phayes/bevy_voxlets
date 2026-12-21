import package::tiles::{bins, TILE, bucket, candidate, tile_grid};
import package::fade::volume_pixel;
import nibe_gpu::bits::rank::{mask_rank_u32, mask_rank_u64};
import nibe_gpu::math::integer::wide::U64;
import nibe_gpu::rand::sample::cosine_hemisphere_direction;
import nibe_gpu::transforms::frame::orthonormal_basis;

import package::scene::{View, Previous, Instance};

@id(0) override LOCAL_LOD:bool=false;
@id(1) override CACHE_REGION:bool=false;
@id(2) override PACKED:bool=false;
@id(3) override GROUPED:bool=false;
@group(0) @binding(0) var<uniform> view:View;
@group(0) @binding(1) var<uniform> previous:Previous;
@group(0) @binding(2) var<storage,read> items:array<Instance>;
@group(0) @binding(3) var<storage,read> blocks:array<u32>;

@group(0) @binding(4) var previous_depth:texture_depth_2d;
@group(0) @binding(5) var<storage,read> tiles:array<vec2u>;

// The timed and production shaders compile without the counter binding.
@if(voxlet_counts) @group(0) @binding(6) var<storage,read_write> counts:array<atomic<u32>,8>;
@if(voxlet_counts) var<private> visits:vec4u;
@if(voxlet_counts) fn record(hit:Hit) {
    if visits.x>0u {
        atomicAdd(&counts[1],1u);
        atomicAdd(&counts[2],visits.x);
        atomicAdd(&counts[3],visits.y);
        atomicAdd(&counts[4],visits.z);
        atomicAdd(&counts[7],visits.w);
    }
    if hit.offset!=EMPTY {atomicAdd(&counts[5],1u);}
}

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
@vertex fn tile_bounds(@builtin(vertex_index) i:u32,@builtin(instance_index) slot:u32)->Vertex {
    let record=tiles[slot];
    let t=vec2u(record.y&65535u,record.y>>16u);
    let top=(vec2f(t)*8.)/view.viewport.zw;
    let bottom=top+8./view.viewport.zw;
    let r=vec4f(top.x,1.-bottom.y,bottom.x,1.-top.y)*2.-1.;
    return Vertex(quad(r,i),record.x,0u);
}
fn cell_coord(item:Instance,idx:u32)->vec3u{
    let dims=item.dims/4u;
    let b=idx/64u;
    let block=vec3u(b%dims.x,(b/dims.x)%dims.y,b/(dims.x*dims.y));
    return block*4u+vec3u(idx%4u,(idx/4u)%4u,(idx/16u)%4u);
}
// Project a conservative screen rectangle for each occupied cell. Crossing
// the eye plane needs a larger proxy, never a negative projected size.
@vertex fn splat_bounds(@builtin(vertex_index) v:u32,@builtin(instance_index) id:u32)->Vertex {
    let item=items[id];
    let idx=v/6u;
    let centre=item.lower+(vec3f(cell_coord(item,blocks[1u+idx]))+0.5)*item.edge;
    let m=view.clip*item.model;
    let p=m*vec4f(centre,1.);
    let e=(abs(m[0])+abs(m[1])+abs(m[2]))*(0.5*item.edge);
    var r=item.rect;
    if p.w>e.w {
        let a=vec4f(p.xy-e.xy,p.xy+e.xy);
        let lo=a/(p.w+e.w);
        let hi=a/(p.w-e.w);
        // Include subpixel rasterisation rounding at quad edges.
        let pad=0.04/view.viewport.zw;
        r=vec4f(min(lo.xy,hi.xy)-pad,max(lo.zw,hi.zw)+pad);
    }else if p.w+e.w<=0. { r=vec4f(2.); }
    return Vertex(quad(r,v%6u),id,idx);
}
const EMPTY=0xffffffffu;
fn draw(key:u32)->f32 {
    let state=key*747796405u+2891336453u;
    let word=((state>>((state>>28u)+4u))^state)*277803737u;
    return (f32(((word>>22u)^word)>>9u)+0.5)/8388608.;
}
fn world(pixel:vec2f,z:f32)->vec3f {
    let xy=((pixel-view.viewport.xy)/view.viewport.zw-0.5)*vec2f(2.,-2.);
    let q=view.world*vec4f(xy,z,1.);
    return q.xyz/q.w;
}
struct Hit { pos:vec3f, offset:u32, dir:vec3f }
struct Ray { o:vec3f, d:vec3f }
fn local_ray(item:Instance,pixel:vec2f)->Ray {
    let near=world(pixel,1.);
    let o=(item.inv*vec4f(near,1.)).xyz;
    // Unit length in the bake's coordinate system, including nonuniform scale.
    let d=normalize((item.inv*vec4f(world(pixel,0.25)-near,0.)).xyz);
    return Ray(o,d);
}
// A tagged word offset preserves the mip identity through deferred
// shading. Storage bindings are limited to far fewer than 2^31 words.
const PARENT:u32=0x80000000u;
@if(voxlet_parent) @group(0) @binding(11) var<storage,read> parent_mip:array<u32>;
fn word(i:u32)->u32 {
    @if(voxlet_parent) if (i&PARENT)!=0u {return parent_mip[i^PARENT];}
    return blocks[i];
}
fn rate(i:u32,item:Instance,d:vec3f)->f32 {
    if (item.flags&1u)==0u { return bitcast<f32>(word(i+4u)); }
    let rates=vec3f(unpack2x16float(word(i+4u)),unpack2x16float(word(i+5u)).x);
    return length(rates*d);
}
// A mip descriptor contains flags + word stride, constant RGB, the
// record base and the start of the optional separate half-rate plane.
// The parent occupies another binding. Offsets keep the binding tag.
fn descriptor(base:u32)->vec4u {
    return vec4u(word(base),word(base+1u),word(base+2u),word(base+3u));
}
fn compact_rate(i:u32,rank:u32,base:u32,desc:vec4u,item:Instance,d:vec3f)->f32 {
    if (desc.x&2u)!=0u {
        if (item.flags&1u)!=0u {
            let k=vec3f(unpack2x16float(word(i+3u)),unpack2x16float(word(i+2u)).y);
            return length(k*d);
        }
        if (desc.x&4u)!=0u {return unpack2x16float(word(i+2u)).y;}
        return bitcast<f32>(word(i+3u));
    }
    if (desc.x&4u)!=0u {
        return unpack2x16float(word(base+desc.w+rank/2u))[rank&1u];
    }
    return rate(i,item,d);
}
fn directory(base:u32,dim:vec3u,q:vec3u)->u32 {
    let groups=(dim+3u)/4u;
    let p=q/4u;
    let h=base+4u+3u*(p.x+groups.x*(p.y+groups.y*p.z));
    let b=q%4u;
    let rank=mask_rank_u64(U64(vec2u(word(h),word(h+1u))),b.x+4u*b.y+16u*b.z);
    if !rank.present {return EMPTY;}
    return base+word(h+2u)+3u*rank.rank;
}
// Zero chooses a fine block. The last region can span half a block.
struct Projection { scale:f32, w:vec4f }
fn projection(item:Instance)->Projection {
    let t=transpose(view.clip*item.model);
    let scale=0.5*item.edge*max(length(t[0].xyz)*view.viewport.z,length(t[1].xyz)*view.viewport.w);
    return Projection(scale,t[3]);
}
fn selected_header(item:Instance,screen_size:Projection,region:vec3u,id:u32)->u32 {
    let dim=(item.dims+7u)/8u;
    let table=arrayLength(&blocks)-dim.x*dim.y*dim.z;
    let limit=bitcast<f32>(blocks[table+id]);
    let fine_start=region*8u;
    let span=min(item.dims-fine_start,vec3u(8u));
    let centre=item.lower+(vec3f(fine_start)+0.5*vec3f(span))*item.edge;
    return select(0u,PARENT+3u*id,screen_size.scale<=limit*dot(screen_size.w,vec4f(centre,1.)));
}

@if(voxlet_table) @group(0) @binding(7) var<storage,read_write> write_headers:array<u32>;
@if(voxlet_table) @group(0) @binding(8) var<storage,read> read_headers:array<u32>;
// One dispatch per resident batch. A view owns its table even when two
// views share an immutable field. Shadow maps use their own projection.
@if(voxlet_table) @compute @workgroup_size(64)
fn select_regions(@builtin(global_invocation_id) tid:vec3u){
    let item=items[tid.y];
    let dims=(item.dims+7u)/8u;
    let count=dims.x*dims.y*dims.z;
    let id=tid.x;
    if id>=count {return;}
    let region=vec3u(id%dims.x,(id/dims.x)%dims.y,id/(dims.x*dims.y));
    write_headers[tid.y*count+id]=selected_header(item,projection(item),region,id);
    @if(voxlet_counts) if id==0u {atomicAdd(&counts[7],count);}
}
@if(voxlet_cuts || voxlet_hierarchy) @group(0) @binding(12) var<storage,read> cut_words:array<u32>;
@if(voxlet_cuts) @group(0) @binding(9) var<storage,read> instance_cuts:array<u32>;

// Each lane keeps its own first event. A scalar pass uses the exact same
// intervals and decoding, with only lane zero live after specialization.
// Online proxy fitting needs exact segment attenuation and an entry
// material even when all four stochastic lanes miss a translucent cell.
// This state is stripped from all renderer builds.
@if(voxlet_proxy) struct Transfer { tau:f32, first:f32, offset:u32 }
@if(voxlet_proxy) var<private> transfer:Transfer;
struct Events { offsets:vec4u, distances:vec4f }
// A local ray has unit direction. Bounds are relative to item.lower.
// stop is a distance from ray.o in those same units, including for shear.
struct RayBounds { lo:vec3f, hi:vec3f, stop:f32 }
fn full_bounds(item:Instance,pixel:vec2f,ray:Ray,stop_z:f32)->RayBounds {
    var dist=1e20;
    if stop_z>0. {
        let stop=(item.inv*vec4f(world(pixel,stop_z),1.)).xyz;
        dist=dot(stop-ray.o,ray.d);
    }
    return RayBounds(vec3f(0.),vec3f(item.dims)*item.edge,dist);
}

fn walk(instance:u32,item:Instance,ray:Ray,region_bounds:RayBounds,seed:u32,field:u32,
        multi:bool,events:ptr<function,Events>)->Hit {
    @if(voxlet_counts) atomicAdd(&counts[0],1u);
    let miss=Hit(vec3f(0.),EMPTY,vec3f(0.));
    let o=ray.o;
    let d=ray.d;
    let origin=o-item.lower;
    let h=item.edge;
    let parallel=abs(d)<vec3f(1e-8);
    if any(parallel & ((origin<region_bounds.lo)|(origin>=region_bounds.hi))){return miss;}
    let inv=1./select(d,vec3f(1.),parallel);
    let a=select((region_bounds.lo-origin)*inv,vec3f(-1e20),parallel);
    let b=select((region_bounds.hi-origin)*inv,vec3f(1e20),parallel);
    let lo=min(a,b);
    let up=max(a,b);
    var entry=max(0.,max(lo.x,max(lo.y,lo.z)));
    // The caller still tests exact depth for ties and sub-cell contacts.
    @if(voxlet_proxy) let limit=region_bounds.stop;
    @if(!voxlet_proxy) let limit=region_bounds.stop+max(h*0.001,abs(region_bounds.stop)*0.00002);
    let end=min(limit,min(up.x,min(up.y,up.z)));
    if entry>=end {return miss;}
    let dims=vec3i(item.dims);
    var cell=clamp(vec3i(floor((origin+d*entry)/h)),vec3i(0),dims-1);
    let forward=select(vec3i(0),vec3i(1),d>vec3f(0.));
    let blocks_dim=item.dims/4u;
    let groups=(blocks_dim+1u)/2u;
    let count=groups.x*groups.y*groups.z;
    let prefix=field;
    let payload=prefix+3u*blocks_dim.x*blocks_dim.y*blocks_dim.z;
    @if(!voxlet_table) var metric:Projection;
    @if(!voxlet_table && !voxlet_proxy) if LOCAL_LOD {metric=projection(item);}
    @if(!voxlet_table) var last=EMPTY;
    var choice=0u;
    @if(voxlet_cuts) let band=instance_cuts[instance];
    @if(voxlet_cuts) var membership=0u;
    @if(voxlet_hierarchy) var owner=0u;
    @if(voxlet_hierarchy) var span=0u;
    @if(voxlet_hierarchy) var first=vec3u(0u);
    let stride=5u+(item.flags & 1u);
    var fine_info=vec4u(0u);
    var coarse_info=vec4u(0u);
    if PACKED {
        fine_info=descriptor(field);
        @if(voxlet_cuts) coarse_info=descriptor(PARENT);
    }
    @if(!voxlet_proxy) var budget=-log(1.-draw(seed));
    var lanes=vec4f(0.);
    if multi {lanes=-log(1.-fract(draw(seed)+vec4f(0.,0.25,0.5,0.75)));}
    for(var j=0;j<dims.x+dims.y+dims.z+3;j++) {
        let c=vec3u(cell);
        let q=c/4u;
        var header=prefix+3u*(q.x+blocks_dim.x*(q.y+blocks_dim.y*q.z));
        var coarse=false;
        @if(!voxlet_proxy) if LOCAL_LOD {
            let region=q/2u;
            let id=region.x+groups.x*(region.y+groups.y*region.z);
            @if(voxlet_table) choice=read_headers[instance*count+id];
            @if(!voxlet_table) if !CACHE_REGION || last!=id {
                last=id;
                choice=selected_header(item,metric,region,id);
                @if(voxlet_counts) visits.w+=1u;
            }
            coarse=choice!=0u;
            header=select(header,choice,coarse);
        }
        // Cache the decision until the ray leaves the 8³ region. If
        // all eight fine blocks are empty we can cross the entire
        // region with the ordinary empty-block jump at twice the scale.
        @if(voxlet_cuts) {
            let region=q/2u;
            let id=region.x+groups.x*(region.y+groups.y*region.z);
            if last!=id {
                last=id;
                membership=cut_words[id];
                @if(voxlet_counts) visits.w+=1u;
            }
            coarse=(membership&band)!=0u;
            header=select(header,PARENT+3u*id,coarse);
        }
        // A flat owner map encodes the chosen scale and the address
        // of its shared block. The walk stays in finest-grid units.
        @if(voxlet_hierarchy) {
            // Unsigned underflow also detects an exit through a low face.
            if any((q-first)>=vec3u(span)) {
                owner=cut_words[header/3u];
                span=1u<<(owner>>30u);
                first=q&vec3u(~(span-1u));
                @if(voxlet_counts) visits.w+=1u;
            }
            header=owner&0x3fffffffu;
            coarse=(owner>>30u)!=0u;
        }
        let info=select(fine_info,coarse_info,coarse);
        let base=select(field,PARENT,coarse);
        if PACKED {
            header+=4u;
            if GROUPED && (info.x&8u)!=0u {
                header=directory(base,select(blocks_dim,groups,coarse),select(q,q/2u,coarse));
            }
        }
        var mask=vec2u(0u);
        if !GROUPED || header!=EMPTY {mask=vec2u(word(header),word(header+1u));}
        let vacant=(mask.x|mask.y)==0u;
        @if(voxlet_counts) visits+=vec4u(1u,u32(vacant),u32(coarse),0u);
        @if(voxlet_cuts) let jump=select(1,2,coarse||(membership&(band<<8u))==0u);
        @if(!voxlet_hierarchy && !voxlet_cuts) let jump=select(1,2,coarse);
        @if(!voxlet_hierarchy) let local=select(c,c/2u,jump==2);
        @if(voxlet_hierarchy) let jump=1i<<(owner>>30u);
        @if(voxlet_hierarchy) let local=c>>vec3u(owner>>30u);
        // Each segment has exactly one owner. Coarse and fine steps end
        // on integer planes in the fine grid and consume a shared budget.
        // Each 32-bit half contains two adjacent Z slices. Test the
        // 2³ octant in that half before stepping one cell at a time.
        // Bits 0,1,4,5 in each 16-bit slice are its lower-left 2×2.
        // All widths are powers of two in the finest grid, including
        // when the selected mip increases jump.
        let high=(local.z&2u)!=0u;
        let slices=select(mask.x,mask.y,high);
        let shift=(local.x&2u)+4u*(local.y&2u);
        let empty=((slices>>shift)&0x00330033u)==0u;
        let width=select(1,select(2,4,vacant),empty)*jump;
        let block_min=cell&vec3i(-width);
        let boundary=block_min+width*forward;
        let next=select((vec3f(boundary)*h-origin)*inv,vec3f(1e30),parallel);
        let exit=min(end,min(next.x,min(next.y,next.z)));
        let sub=local%4u;
        let bit=sub.x+4u*sub.y+16u*sub.z;
        // Test just the half containing this cell. A high-half hit
        // also counts all occupied cells in the low half of the brick.
        let found=mask_rank_u32(slices,bit&31u);
        if found.present && exit>entry {
            let within=found.rank+select(0u,countOneBits(mask.x),high);
            let rank=word(header+2u)+within;
            var i=0u;
            var k=0.;
            if PACKED {
                // Use a virtual colour word just before a constant-colour record.
                i=base+info.z+(info.x>>8u)*rank-(info.x&1u);
                k=compact_rate(i,rank,base,info,item,d);
            } else {
                @if(!voxlet_hierarchy) i=select(payload,PARENT+3u*count,coarse)+stride*rank;
                @if(voxlet_hierarchy) i=word(header+2u)+stride*within;
                k=rate(i,item,d);
            }
            let tau=k*(exit-entry);
            @if(voxlet_proxy) if tau>0. {
                transfer.tau+=tau;
                if transfer.offset==EMPTY {transfer.offset=i; transfer.first=entry;}
            }
            if multi {
                // A zero rate cannot win. Keep division finite even for
                // lanes whose tentative distance will be discarded.
                let won=((*events).offsets==vec4u(EMPTY)) & (lanes<vec4f(tau));
                (*events).offsets=select((*events).offsets,vec4u(i),won);
                let distance=entry+lanes/select(1.,k,k>0.);
                (*events).distances=select((*events).distances,distance,won);
                @if(!voxlet_proxy) if all((*events).offsets!=vec4u(EMPTY)) {break;}
                lanes-=vec4f(tau);
            } else {
                // Support-only proxy probes need no material samples.
                @if(!voxlet_proxy) if budget<tau {return Hit(o+d*(entry+budget/k),i,d);}
                @if(!voxlet_proxy) budget-=tau;
            }
        }
        if exit>=end {break;}
        let crossed=next<=vec3f(exit);
        let along=clamp(vec3i(floor((origin+d*exit)/h)),block_min,block_min+width-1);
        cell=select(along,boundary+forward-1,crossed);
        // Negative coordinates wrap beyond the grid on conversion.
        if any(vec3u(cell)>=item.dims){break;}
        entry=max(entry,exit);
    }
    return miss;
}
fn trace(instance:u32,item:Instance,pixel:vec2f,seed:u32,stop_z:f32,field:u32)->Hit {
    var unused:Events;
    let ray=local_ray(item,pixel);
    return walk(instance,item,ray,full_bounds(item,pixel,ray,stop_z),seed,field,false,&unused);
}
// A caller with a prepared ray can restrict the walk to conservative
// occupied cell faces. This never changes the grid or the optical samples.
fn packet_ray(instance:u32,item:Instance,ray:Ray,region_bounds:RayBounds,seed:u32,field:u32)->Events {
    var events=Events(vec4u(EMPTY),vec4f(0.));
    _ = walk(instance,item,ray,region_bounds,seed,field,true,&events);
    return events;
}
// Four stratified optical samples along a common centre ray. For per-lane
// depth tests pass the farthest reverse-Z limit, then test each hit.
fn packet(instance:u32,item:Instance,pixel:vec2f,seed:u32,stop_z:f32,field:u32)->Events {
    let ray=local_ray(item,pixel);
    return packet_ray(instance,item,ray,full_bounds(item,pixel,ray,stop_z),seed,field);
}
fn screen(p:vec4f)->vec2f{return p.xy/p.w*vec2f(0.5,-0.5)+0.5;}
fn oct(n:vec3f)->u32{
    let a=n.xy/dot(abs(n),vec3f(1.));
    let b=(1.-abs(a.yx))*select(vec2f(-1.),vec2f(1.),a>=vec2f(0.));
    let v=vec2u(round((select(a,b,n.z<0.)*0.5+0.5)*4095.));
    return v.x|(v.y<<12u);
}
fn factor(i:u32,flags:u32)->mat3x3f {
    if PACKED && (flags&2u)!=0u {
        let first=word(i+1u);
        let diag=unpack4x8unorm(first).xyz*(255./254.);
        let off=vec3f(unpack4x8snorm(first).w,unpack4x8snorm(word(i+2u)).xy);
        return mat3x3f(vec3f(diag.x,off.xy),vec3f(0.,diag.y,off.z),vec3f(0.,0.,diag.z));
    }
    let a=unpack2x16float(word(i+1u));
    let b=unpack2x16float(word(i+2u));
    let c=unpack2x16float(word(i+3u));
    return mat3x3f(vec3f(a,b.x),vec3f(0.,b.y,c.x),vec3f(0.,0.,c.y));
}
// Return the sampled vector before normalizing. Apply the inverse
// transpose and normalize once in the caller's shading space.
fn local_normal_vector(record:u32,dir:vec3f,seed:u32,flags:u32,lane:u32)->vec3f {
    let l=factor(record,flags);
    // Nibe's SGGX visible-normal construction with a pre-factored matrix.
    let basis=orthonormal_basis(normalize((-dir)*l));
    let u=vec2f(draw(seed^0x723de134u),draw(seed^0xe729ab11u));
    let offset=vec2f(0.5*f32(lane&1u),0.25*f32(lane));
    return l*(basis*cosine_hemisphere_direction(fract(u+offset)));
}
fn sample_normal(hit:Hit,item:Instance,seed:u32,flags:u32,lane:u32)->vec3f {
    let local=local_normal_vector(hit.offset,hit.dir,seed,flags,lane);
    return normalize((vec4f(local,0.)*item.inv).xyz);
}
fn pixel_key(p:vec2f,seed:u32)->u32 {
    return (u32(p.x)+65537u*u32(p.y))^(seed*0xda3e39cbu);
}
// Signed projected coordinates are intentional when the pivot is offscreen.
fn pixel_shift(anchor:vec2f)->u32 {
    let cell=vec2i(floor(anchor));
    return bitcast<u32>(cell.x)+65537u*bitcast<u32>(cell.y);
}
fn key(pixel:vec2f,shift:u32,seed:u32)->u32 {
    return (pixel_key(pixel,0u)-shift)^pixel_key(vec2f(0.),seed);
}
fn sample_key(item:Instance,p:vec2f,light:bool)->u32 {
    return key(p,item.shift,item.seed)^select(item.phase*0x9e3779b9u,0x81798ba7u,light);
}
// Bits 16..31 select near vs volume. Bits 1..14 encode an independent
// cross-level threshold and bit 15 selects its complement. Bit 0 is the fit.
fn owns(item:Instance, p:vec2f, phase:u32)->bool {
    let salt=((item.seed ^ (item.seed>>16u))<<1u)&65534u;
    let tag=(item.flags & 0xffff0000u) | salt;
    if !volume_pixel(p,tag,phase) {return false;}
    let cut = (item.flags >> 1u) & 16383u;
    if cut == 0u {return true;}
    let level_tag=(cut << 18u) | (salt ^ 0xd132u);
    let coarse=volume_pixel(p.yx,level_tag,phase*3u);
    return coarse == ((item.flags&32768u)!=0u);
}
struct Output {
    @builtin(frag_depth) z:f32, @location(0) g:vec4u,
    @location(1) route:u32, @location(2) n:vec4f, @location(3) motion:vec2f,
}
fn shade(item:Instance,hit:Hit,seed:u32,field:u32)->Output {
    @if(voxlet_counts && !voxlet_index) record(hit);
    if hit.offset==EMPTY {discard;}
    let pos=item.model*vec4f(hit.pos,1.);
    let clip=view.clip*pos;
    if clip.z<0. || clip.z>clip.w {discard;}
    let velocity=motion(item,hit,pos);
    let surface=material(item,hit,seed,field);
    return Output(clip.z/clip.w,surface.g,surface.route,surface.n,velocity);
}
fn motion(item:Instance,hit:Hit,pos:vec4f)->vec2f {
    return screen(view.stable*pos)-screen(previous.stable*vec4f(vec4f(hit.pos,1.)*item.old,1.));
}
struct Surface {
    @location(0) g:vec4u, @location(1) route:u32, @location(2) n:vec4f,
}
fn material(item:Instance,hit:Hit,seed:u32,field:u32)->Surface {
    var flags=0u;
    if PACKED { flags=word(field); }
    let n=sample_normal(hit,item,seed,flags,0u);
    let color=select(hit.offset,field+1u,PACKED&&(flags&1u)!=0u);
    let base=unpack4x8unorm(word(color)).xyz;
    let g=vec4u(pack4x8unorm(vec4f(pow(base,vec3f(1./2.2)),0.82)),item.material.x,
        item.material.y,oct(n)|(6u<<24u));
    return Surface(g,1u,vec4f(n*0.5+0.5,1.));
}
@fragment fn camera(v:Vertex)->Output {
    let item=items[v.id];
    if !owns(item,v.p.xy,item.phase) {discard;}
    let seed=sample_key(item,v.p.xy,false);
    return shade(item,trace(v.id,item,v.p.xy,seed,0.,0u),seed,0u);
}
@fragment fn clipped(v:Vertex)->Output {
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

// Each splat samples its own exponential clock. The depth buffer takes
// the earliest event. Independent clocks preserve exp(-sum(tau)) even
// when fragments arrive out of order or several instances overlap.
fn splat(v:Vertex,item:Instance,seed:u32)->Hit {
    @if(voxlet_counts) atomicAdd(&counts[6],1u);
    let ray=local_ray(item,v.p.xy);
    let c=cell_coord(item,blocks[1u+v.index]);
    let origin=ray.o-item.lower-vec3f(c)*item.edge;
    let parallel=abs(ray.d)<vec3f(1e-8);
    if any(parallel&((origin<vec3f(0.))|(origin>=vec3f(item.edge)))){discard;}
    let inv=1./select(ray.d,vec3f(1.),parallel);
    let a=select(-origin*inv,vec3f(-1e20),parallel);
    let b=select((item.edge-origin)*inv,vec3f(1e20),parallel);
    let lo=min(a,b);
    let hi=max(a,b);
    let enter=max(0.,max(lo.x,max(lo.y,lo.z)));
    let exit=min(hi.x,min(hi.y,hi.z));
    if exit<=enter {discard;}
    @if(voxlet_counts) atomicAdd(&counts[1],1u);
    let dims=item.dims/4u;
    let i=1u+blocks[0]+3u*dims.x*dims.y*dims.z+(5u+(item.flags&1u))*v.index;
    let k=rate(i,item,ray.d);
    let budget=-log(1.-draw(seed^(blocks[1u+v.index]*0x63d83595u)));
    if budget>=k*(exit-enter){discard;}
    return Hit(ray.o+ray.d*(enter+budget/k),i,ray.d);
}
@fragment fn splat_camera(v:Vertex)->Output{
    let item=items[v.id];
    if !owns(item,v.p.xy,item.phase){discard;}
    let seed=sample_key(item,v.p.xy,false);
    return shade(item,splat(v,item,seed),seed,0u);
}
@fragment fn splat_shadow(v:Vertex)->@builtin(frag_depth) f32 {
    let item=items[v.id];
    if !owns(item,v.p.xy,0u){discard;}
    return light_depth(item,splat(v,item,sample_key(item,v.p.xy,true)));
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
@if(voxlet_index) @fragment fn scene_camera(v:Vertex)->Output {
    let winner=nearest(v,false,textureLoad(previous_depth,vec2i(v.p.xy),0));
    if winner.id==EMPTY {discard;}
    return shade(items[winner.id],winner.hit,winner.seed,index_words[1u+winner.id]);
}
@if(voxlet_index) @fragment fn scene_shadow(v:Vertex)->@builtin(frag_depth) f32 {
    let winner=nearest(v,true,0.);
    if winner.id==EMPTY {discard;}
    return light_depth(items[winner.id],winner.hit);
}

@if(voxlet_index) @fragment fn unclipped_scene_camera(v:Vertex)->Output {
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
fn resolve_visible(@builtin(position) p:vec4f)->Surface {
    let w=textureLoad(visible,vec2i(p.xy),0);
    if w.x==0u {discard;}
    let id=w.x-1u;
    let item=items[id];
    // Only the incident direction and record address enter the material.
    let hit=Hit(vec3f(0.),w.y,local_ray(item,p.xy).d);
    return material(item,hit,sample_key(item,p.xy,false),index_words[1u+id]);
}
