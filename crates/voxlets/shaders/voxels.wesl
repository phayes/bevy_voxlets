// Read packed voxels, trace rays through them and choose which samples they own. Nothing here
// depends on a camera or an output format.
import lodlets_core::fade::volume_pixel;
import nibe_gpu::bits::rank::{mask_rank_u32, mask_rank_u64};
import nibe_gpu::math::integer::wide::U64;
import nibe_gpu::rand::sample::cosine_hemisphere_direction;
import nibe_gpu::transforms::frame::orthonormal_basis;

import lodlets_core::scene::Instance;

@id(2) public override PACKED:bool=false;
@id(3) public override GROUPED:bool=false;
@group(0) @binding(2) public var<storage,read> items:array<Instance>;
// The voxels' data. The original `Voxlet` renderer and the bakers bind it with everything else.
@if(voxlet_field) @group(0) @binding(3) var<storage,read> blocks:array<u32>;
@if(!voxlet_field) @group(1) @binding(0) var<storage,read> blocks:array<u32>;

// The timed and production shaders compile without the counter binding.
@if(voxlet_counts) @group(0) @binding(6) var<storage,read_write> counts:array<atomic<u32>,8>;
@if(voxlet_counts) public var<private> visits:vec4u;
@if(voxlet_counts) public fn record(hit:Hit) {
    if visits.x>0u {
        atomicAdd(&counts[1],1u);
        atomicAdd(&counts[2],visits.x);
        atomicAdd(&counts[3],visits.y);
        atomicAdd(&counts[4],visits.z);
        atomicAdd(&counts[7],visits.w);
    }
    if hit.offset!=EMPTY {atomicAdd(&counts[5],1u);}
}

public const EMPTY=0xffffffffu;
public fn draw(key:u32)->f32 {
    let state=key*747796405u+2891336453u;
    let word=((state>>((state>>28u)+4u))^state)*277803737u;
    return (f32(((word>>22u)^word)>>9u)+0.5)/8388608.;
}
public struct Hit { pos:vec3f, offset:u32, dir:vec3f }
public struct Ray { o:vec3f, d:vec3f }
// A tagged word offset preserves the mip identity through deferred
// shading. Storage bindings are limited to far fewer than 2^31 words.
const PARENT:u32=0x80000000u;
@if(voxlet_cuts) @group(0) @binding(11) var<storage,read> parent_mip:array<u32>;
public fn word(i:u32)->u32 {
    @if(voxlet_cuts) if (i&PARENT)!=0u {return parent_mip[i^PARENT];}
    return blocks[i];
}
public fn rate(i:u32,item:Instance,d:vec3f)->f32 {
    if (item.flags&1u)==0u { return bitcast<f32>(word(i+4u)); }
    let rates=vec3f(unpack2x16float(word(i+4u)),unpack2x16float(word(i+5u)).x);
    return length(rates*d);
}
// A mip descriptor contains flags + word stride, constant RGB, the
// record base and the start of the optional separate half-rate plane.
// The parent occupies another binding. Offsets keep the binding tag.
public fn descriptor(base:u32)->vec4u {
    return vec4u(word(base),word(base+1u),word(base+2u),word(base+3u));
}
public fn compact_rate(i:u32,rank:u32,base:u32,desc:vec4u,item:Instance,d:vec3f)->f32 {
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
public fn directory(base:u32,dim:vec3u,q:vec3u)->u32 {
    let groups=(dim+3u)/4u;
    let p=q/4u;
    let h=base+4u+3u*(p.x+groups.x*(p.y+groups.y*p.z));
    let b=q%4u;
    let rank=mask_rank_u64(U64(vec2u(word(h),word(h+1u))),b.x+4u*b.y+16u*b.z);
    if !rank.present {return EMPTY;}
    return base+word(h+2u)+3u*rank.rank;
}
@if(voxlet_cuts || voxlet_hierarchy) @group(0) @binding(12) var<storage,read> cut_words:array<u32>;
@if(voxlet_cuts) @group(0) @binding(9) var<storage,read> instance_cuts:array<u32>;

// Each lane keeps its own first event. A scalar pass uses the exact same
// intervals and decoding, with only lane zero live after specialization.
// Online proxy fitting needs exact segment attenuation and an entry
// material even when all four stochastic lanes miss a translucent cell.
// This state is stripped from all renderer builds.
@if(voxlet_proxy) public struct Transfer { tau:f32, first:f32, offset:u32 }
@if(voxlet_proxy) public var<private> transfer:Transfer;
public struct Events { offsets:vec4u, distances:vec4f }
// A local ray has unit direction. Bounds are relative to item.lower.
// stop is a distance from ray.o in those same units, including for shear.
public struct RayBounds { lo:vec3f, hi:vec3f, stop:f32 }

public fn walk(instance:u32,item:Instance,ray:Ray,region_bounds:RayBounds,seed:u32,field:u32,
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
    // Position of this ray's jumps in the third header word of an empty block.
    @if(!voxlet_hierarchy && !voxlet_cuts)
    let direction=u32(4*(forward.x+2*forward.y+4*forward.z));
    let blocks_dim=item.dims/4u;
    let groups=(blocks_dim+1u)/2u;
    let count=groups.x*groups.y*groups.z;
    let prefix=field;
    let payload=prefix+3u*blocks_dim.x*blocks_dim.y*blocks_dim.z;
    @if(voxlet_cuts) var last=EMPTY;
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
        @if(!voxlet_hierarchy && !voxlet_cuts) let jump=1;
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
        var low=cell&vec3i(-width);
        var top=low+width;
        // Empty blocks say how many blocks a ray in this direction can cross at once.
        @if(!voxlet_hierarchy && !voxlet_cuts)
        if vacant && (!GROUPED || header!=EMPTY) {
            let more=4*max(i32((word(header+2u)>>direction)&15u)-1,0);
            low-=more*(1-forward);
            top+=more*forward;
        }
        let boundary=select(low,top,forward==vec3i(1));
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
        // Jumps can reach past the grid. Rounding must not move a ray along its face out of it.
        let along=clamp(vec3i(floor((origin+d*exit)/h)),max(low,vec3i(0)),min(top,dims)-1);
        cell=select(along,boundary+forward-1,crossed);
        // Negative coordinates wrap beyond the grid on conversion.
        if any(vec3u(cell)>=item.dims){break;}
        entry=max(entry,exit);
    }
    return miss;
}
// A caller with a prepared ray can restrict the walk to conservative
// occupied cell faces. This never changes the grid or the optical samples.
public fn packet_ray(instance:u32,item:Instance,ray:Ray,region_bounds:RayBounds,seed:u32,field:u32)->Events {
    var events=Events(vec4u(EMPTY),vec4f(0.));
    _ = walk(instance,item,ray,region_bounds,seed,field,true,&events);
    return events;
}
public fn factor(i:u32,flags:u32)->mat3x3f {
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
public fn sample_normal(hit:Hit,item:Instance,seed:u32,flags:u32,lane:u32)->vec3f {
    let local=local_normal_vector(hit.offset,hit.dir,seed,flags,lane);
    return normalize((vec4f(local,0.)*item.inv).xyz);
}
fn pixel_key(p:vec2f,seed:u32)->u32 {
    return (u32(p.x)+65537u*u32(p.y))^(seed*0xda3e39cbu);
}
// Signed projected coordinates are intentional when the pivot is offscreen.
public fn pixel_shift(anchor:vec2f)->u32 {
    let cell=vec2i(floor(anchor));
    return bitcast<u32>(cell.x)+65537u*bitcast<u32>(cell.y);
}
public fn key(pixel:vec2f,shift:u32,seed:u32)->u32 {
    return (pixel_key(pixel,0u)-shift)^pixel_key(vec2f(0.),seed);
}
public fn sample_key(item:Instance,p:vec2f,light:bool)->u32 {
    return key(p,item.shift,item.seed)^select(item.phase*0x9e3779b9u,0x81798ba7u,light);
}
// Bits 16–31 divide pixels between triangles and voxels. Bit 0 selects the coverage fit.
// For standalone voxels, bits 1–14 set the blend between voxel sizes and bit 15 reverses
// the selection. Combined models use one size at a time and reserve bit 1 for PAINTED_VOXELS.
public fn owns(item:Instance, p:vec2f, phase:u32)->bool {
    let salt=((item.seed ^ (item.seed>>16u))<<1u)&65534u;
    let tag=(item.flags & 0xffff0000u) | salt;
    if !volume_pixel(p,tag,phase) {return false;}
    @if(voxlet_field) {
        let cut = (item.flags >> 1u) & 16383u;
        if cut != 0u {
            let level_tag=(cut << 18u) | (salt ^ 0xd132u);
            let coarse=volume_pixel(p.yx,level_tag,phase*3u);
            return coarse == ((item.flags&32768u)!=0u);
        }
    }
    return true;
}
