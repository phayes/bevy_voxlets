// Read packed voxels, trace rays through them and choose which samples they own. Nothing here
// depends on a camera or an output format.
import lodlets_core::fade::volume_pixel;
import nibe_gpu::bits::rank::mask_rank_u32;
import nibe_gpu::rand::sample::cosine_hemisphere_direction;
import nibe_gpu::transforms::frame::orthonormal_basis;

import lodlets_core::scene::{Instance, REST, SOLID};

// Whether the voxels are in the compact format.
@id(2) public override PACKED:bool=false;
@group(0) @binding(2) public var<storage,read> items:array<Instance>;
// The voxels' data. The far mesh bakers bind it with everything else.
@if(voxlet_field) @group(0) @binding(3) var<storage,read> blocks:array<u32>;
@if(!voxlet_field) @group(1) @binding(0) var<storage,read> blocks:array<u32>;

public const EMPTY=0xffffffffu;
public fn draw(key:u32)->f32 {
    let state=key*747796405u+2891336453u;
    let word=((state>>((state>>28u)+4u))^state)*277803737u;
    return (f32(((word>>22u)^word)>>9u)+0.5)/8388608.;
}
public struct Hit { pos:vec3f, offset:u32, dir:vec3f }
public struct Ray { o:vec3f, d:vec3f }
public fn word(i:u32)->u32 { return blocks[i]; }
public fn rate(i:u32,item:Instance,d:vec3f)->f32 {
    if (item.flags&1u)==0u { return bitcast<f32>(word(i+4u)); }
    let rates=vec3f(unpack2x16float(word(i+4u)),unpack2x16float(word(i+5u)).x);
    return length(rates*d);
}
// A mip descriptor contains flags + word stride, constant RGB, the
// record base and the start of the optional separate half-rate plane.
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

// What stays the same along a ray. Positions are relative to the grid's lower corner.
struct Path {
    origin:vec3f, h:f32, d:vec3f, end:f32,
    // One over `d`, except for axes that the ray is parallel to.
    inv:vec3f,
    // Position of this ray's jumps in the third header word of an empty block.
    direction:u32,
    parallel:vec3<bool>, forward:vec3i, dims:vec3i, blocks_dim:vec3u, headers:u32,
}
// A stretch of a ray inside one voxel or through empty space, and the cell after it. `rank` is how
// many voxels the grid stores before this one.
struct Step { exit:f32, occupied:bool, rank:u32, leaves:bool, cell:vec3i }

// Goes from a place inside `cell` to the end of that voxel or of the empty space around it. There
// are no branches, because neighbouring pixels that take different ones wait for each other.
fn step_from(path:Path,cell:vec3i,entry:f32)->Step {
    let c=vec3u(cell);
    let q=c/4u;
    let header=path.headers+3u*(q.x+path.blocks_dim.x*(q.y+path.blocks_dim.y*q.z));
    let mask=vec2u(word(header),word(header+1u));
    let vacant=(mask.x|mask.y)==0u;
    // Each 32-bit half contains two adjacent Z slices. Test the
    // 2³ octant in that half before stepping one cell at a time.
    // Bits 0,1,4,5 in each 16-bit slice are its lower-left 2×2.
    let high=(c.z&2u)!=0u;
    let slices=select(mask.x,mask.y,high);
    let shift=(c.x&2u)+4u*(c.y&2u);
    let empty=((slices>>shift)&0x00330033u)==0u;
    let width=select(1,select(2,4,vacant),empty);
    // Empty blocks say how many blocks a ray in this direction can cross at once. In others, the
    // same word counts the voxels before the block.
    let third=word(header+2u);
    let more=select(0,4*max(i32((third>>path.direction)&15u)-1,0),vacant);
    let start=cell&vec3i(-width);
    let low=start-more*(1-path.forward);
    let top=start+width+more*path.forward;
    let boundary=select(low,top,path.forward==vec3i(1));
    let next=select((vec3f(boundary)*path.h-path.origin)*path.inv,vec3f(1e30),path.parallel);
    let exit=min(path.end,min(next.x,min(next.y,next.z)));

    // Test just the half containing this cell. A high-half hit
    // also counts all occupied cells in the low half of the brick.
    let sub=c%4u;
    let bit=sub.x+4u*sub.y+16u*sub.z;
    let found=mask_rank_u32(slices,bit&31u);
    let rank=third+found.rank+select(0u,countOneBits(mask.x),high);

    let crossed=next<=vec3f(exit);
    // Jumps can reach past the grid. Rounding must not move a ray along its face out of it.
    let place=vec3i(floor((path.origin+path.d*exit)/path.h));
    let along=clamp(place,max(low,vec3i(0)),min(top,path.dims)-1);
    let after=select(along,boundary+path.forward-1,crossed);
    // Negative coordinates wrap beyond the grid on conversion.
    let leaves=exit>=path.end || any(vec3u(after)>=vec3u(path.dims));
    return Step(exit,found.present && exit>entry,rank,leaves,after);
}

// Where a voxel's record is, and how quickly it absorbs light along `d`.
struct Record { offset:u32, rate:f32 }
fn record(rank:u32,field:u32,payload:u32,info:vec4u,item:Instance,d:vec3f)->Record {
    if PACKED {
        // Use a virtual colour word just before a constant-colour record.
        let i=field+info.z+(info.x>>8u)*rank-(info.x&1u);
        return Record(i,compact_rate(i,rank,field,info,item,d));
    }
    let i=payload+(5u+(item.flags & 1u))*rank;
    return Record(i,rate(i,item,d));
}

public fn walk(item:Instance,ray:Ray,region_bounds:RayBounds,seed:u32,field:u32,
        multi:bool,events:ptr<function,Events>)->Hit {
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
    let direction=u32(4*(forward.x+2*forward.y+4*forward.z));
    let blocks_dim=item.dims/4u;
    let headers=field+select(0u,4u,PACKED);
    let path=Path(origin,h,d,end,inv,direction,parallel,forward,dims,blocks_dim,headers);
    let payload=field+3u*blocks_dim.x*blocks_dim.y*blocks_dim.z;
    var info=vec4u(0u);
    if PACKED {info=descriptor(field);}
    @if(!voxlet_proxy) var budget=-log(1.-draw(seed));
    var lanes=vec4f(0.);
    if multi {lanes=-log(1.-fract(draw(seed)+vec4f(0.,0.25,0.5,0.75)));}
    let most=dims.x+dims.y+dims.z+3;

    // Search for the next voxel without reading its record. Neighbouring pixels wait for each
    // other's longest search once instead of at every voxel that one of them finds. That only pays
    // off if the first voxel usually stops the ray.
    @if(!voxlet_proxy) if !multi && (item.flags&SOLID)!=0u {
        var j=0;
        while j<most {
            // Where the last step started.
            var start=entry;
            var step=Step();
            while j<most {
                j++;
                start=entry;
                step=step_from(path,cell,entry);
                cell=step.cell;
                entry=max(entry,step.exit);
                if step.occupied || step.leaves {break;}
            }
            if step.occupied {
                let own=record(step.rank,field,payload,info,item,d);
                let tau=own.rate*(step.exit-start);
                if budget<tau {return Hit(o+d*(start+budget/own.rate),own.offset,d);}
                budget-=tau;
            }
            if step.leaves {break;}
        }
        return miss;
    }

    for(var j=0;j<most;j++) {
        let step=step_from(path,cell,entry);
        let exit=step.exit;
        if step.occupied {
            let own=record(step.rank,field,payload,info,item,d);
            let i=own.offset;
            let k=own.rate;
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
        if step.leaves {break;}
        cell=step.cell;
        entry=max(entry,exit);
    }
    return miss;
}
// A caller with a prepared ray can restrict the walk to conservative
// occupied cell faces. This never changes the grid or the optical samples.
public fn packet_ray(item:Instance,ray:Ray,region_bounds:RayBounds,seed:u32,field:u32)->Events {
    var events=Events(vec4u(EMPTY),vec4f(0.));
    _ = walk(item,ray,region_bounds,seed,field,true,&events);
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
public fn key(pixel:vec2f,shift:u32,seed:u32)->u32 {
    return (pixel_key(pixel,0u)-shift)^pixel_key(vec2f(0.),seed);
}
public fn sample_key(item:Instance,p:vec2f,phase:u32)->u32 {
    return key(p,item.shift,item.seed)^(phase*0x9e3779b9u);
}
// Keep shadow sampling independent of the frame's phase.
public fn shadow_key(item:Instance,p:vec2f)->u32 {
    return key(p,item.shift,item.seed)^0x81798ba7u;
}
// Whether this instance draws the pixel. Bits 16–31 of flags store the voxel share. REST (bit 2)
// selects the pixels outside that share. Bit 0 selects the coverage fit and bit 1 is reserved for
// PAINTED_VOXELS.
public fn owns(item:Instance, p:vec2f, phase:u32)->bool {
    let salt=((item.seed ^ (item.seed>>16u))<<1u)&65534u;
    let tag=(item.flags & 0xffff0000u) | salt;
    return volume_pixel(p,tag,phase) == ((item.flags & REST)==0u);
}
