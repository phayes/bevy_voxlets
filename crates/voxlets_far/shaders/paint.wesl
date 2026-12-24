// Isolated projection experiment. One reusable layer stack per sample.
// The same sorted mesh crossings delimit all source producers.
import package::proxy_bake::{g,fields,present,child,coarse,probe,encode,bins,Sample,finish_probe,bounds_record,box_at,occupied_box,bin_pad};
import package::proxy_common::{axis,index_of,lattice,tangents};
import package::render::{EMPTY,word,PACKED,GROUPED,directory,descriptor,rate,compact_rate,factor,Events,Ray,RayBounds,walk,transfer,Transfer};

struct Plane {
    u:vec4f, v:vec4f, eye:vec4f, origin:vec4f, // origin.w = physical sample spacing
    size:vec2u, view:u32, capacity:u32,
    apron:f32, use_prior:u32, base:u32, bin_offset:u32,
    layers:u32, pixels:u32, padding:vec2u,
}
struct Crossing { z:f32, face:u32 }

struct Span {
    entry:f32, exit:f32, lo:f32, hi:f32,
    front:u32, back:u32, rgba:u32, shape:u32,
    alpha:f32, back_rgba:u32,
}
@group(0) @binding(16) var<uniform> planes:array<Plane,7>;
var<private> plane:Plane;
@group(0) @binding(17) var<storage,read> vertices:array<vec4f>;
@group(0) @binding(18) var<storage,read> faces:array<vec4u>;
@group(0) @binding(19) var<storage,read_write> lines:array<atomic<u32>>;

@group(0) @binding(20) var<storage,read_write> spans:array<Span>;
@group(0) @binding(21) var<storage,read_write> stats:array<atomic<u32>>;
const BACK:u32=0x80000000u;
fn counter(i:u32)->u32 {return 8u+plane.view*8u+i;}
fn pixel(p:vec3f)->vec2f {
    let a=p-plane.origin.xyz;
    return vec2f(dot(a,plane.u.xyz),dot(a,plane.v.xyz))/plane.origin.w+0.5;
}
fn line_start(p:vec2u)->vec3f {
    return plane.origin.xyz+(f32(p.x)*plane.u.xyz+f32(p.y)*plane.v.xyz)*plane.origin.w;
}
fn clip(p:vec2f)->vec4f {return vec4f((2.*p/vec2f(plane.size)-1.)*vec2f(1.,-1.),0.5,1.);}
fn address(p:vec2u)->u32{return plane.base+p.x+p.y*plane.size.x;}
fn point(p:vec3u)->vec3f {return vertices[index_of(p,g.dims+1u)].xyz;}
fn depth(p:vec3f)->f32 {return dot(plane.origin.xyz-p,plane.eye.xyz);}
struct Corner {
    @builtin(position) pos:vec4f,
    @location(0) @interpolate(flat) face:u32,
    @location(1) z:f32,
}
@vertex fn project_mesh(@builtin(vertex_index) id:u32)->Corner {
    plane=planes[0];
    let q=faces[id/4u];
    let t=tangents((q.w>>1u)&3u);
    let p=point(lattice(q)+(id&1u)*axis(t.x)+((id>>1u)&1u)*axis(t.y));
    return Corner(clip(pixel(p)),id/4u,depth(p));
}
// Raster writes touch disjoint scalar fields. The pairing pass sorts
// those crossings in place and adds the remaining span data only after
// sorting. No second per-pixel array needs to survive rasterization.
fn put_hit(p:u32,i:u32,hit:Crossing){
    let k=16u*p+i/2u;
    if (i&1u)==0u {spans[k].entry=hit.z;spans[k].front=hit.face;}
    else {spans[k].exit=hit.z;spans[k].back=hit.face;}
}
fn get_hit(p:u32,i:u32)->Crossing{
    let k=16u*p+i/2u;
    if (i&1u)==0u {return Crossing(spans[k].entry,spans[k].front);}
    return Crossing(spans[k].exit,spans[k].back);
}
@fragment fn crossings(in:Corner,@builtin(front_facing) reversed:bool)->@location(0) f32 {
    plane=planes[0];
    let p=address(vec2u(in.pos.xy));
    let i=atomicAdd(&lines[p],1u);
    // Flipping clip Y reverses winding. Capture both sides exactly once.
    if i<32u {put_hit(p,i,Crossing(in.z,in.face|select(0u,BACK,reversed)));}
    return 0.;
}
// Unit-length direction. A ray parallel to a shared plane belongs to
// just the cell on the positive side, as in render::walk.
fn slab(o:vec3f,d:vec3f,extent:vec3f)->vec2f {
    let parallel=abs(d)<vec3f(1e-8);
    if any(parallel&((o<vec3f())|(o>=extent))) {return vec2f(1.,0.);}
    let inv=1./select(d,vec3f(1.),parallel);
    let a=select(-o*inv,vec3f(-1e20),parallel);
    let b=select((extent-o)*inv,vec3f(1e20),parallel);
    let l=min(a,b); let h=max(a,b);
    return vec2f(max(l.x,max(l.y,l.z)),min(h.x,min(h.y,h.z)));
}
@compute @workgroup_size(8,8)
fn pair_hits(@builtin(global_invocation_id) id:vec3u){
    plane=planes[id.z];
    report_pairs(pair_pixel(id));
}
fn report_pairs(v:vec4u){
    if v.x!=0u {atomicAdd(&stats[counter(0u)],v.x);}
    if v.y!=0u {atomicAdd(&stats[counter(1u)],v.y);}
    if v.z!=0u {atomicAdd(&stats[counter(2u)],v.z);}
    if v.w!=0u {atomicAdd(&stats[counter(3u)],v.w);}
}
fn pair_pixel(id:vec3u)->vec4u{
    if any(id.xy>=plane.size){return vec4u();}
    let p=address(id.xy);
    let n=atomicLoad(&lines[p]);
    if n==0u{return vec4u();}
    atomicStore(&lines[p],0u);
    if n>32u {return vec4u(1u,1u,0u,0u);}
    if (n&1u)!=0u {return vec4u(1u,0u,1u,0u);}
    for(var i=1u;i<n;i++){
        let key=get_hit(p,i);
        var j=i;
        while j>0u {
            let prev=get_hit(p,j-1u);
            if prev.z<key.z || (prev.z==key.z && prev.face>=key.face){break;}
            put_hit(p,j,prev);
            j--;
        }
        put_hit(p,j,key);
    }
    let bounds=slab(line_start(id.xy),-plane.eye.xyz,g.span);
    for(var i=0u;i<n;i+=2u){
        let a=get_hit(p,i); let b=get_hit(p,i+1u);
        if (a.face&BACK)!=0u || (b.face&BACK)==0u || a.z>=b.z || bounds.x>=bounds.y {
            return vec4u(1u,0u,1u,0u);
        }
        // Keep the wisps just outside the inward net. Adjacent spans
        // stop at their shared midpoint so no optical depth is charged twice.
        var lo=max(bounds.x,a.z-plane.apron);
        var hi=min(bounds.y,b.z+plane.apron);
        if i>0u {lo=max(lo,0.5*(get_hit(p,i-1u).z+a.z));}
        if i+2u<n {hi=min(hi,0.5*(get_hit(p,i+2u).z+b.z));}
        if hi<=lo {return vec4u(1u,0u,1u,0u);}
        spans[16u*p+i/2u]=Span(a.z,b.z,lo,hi,a.face,b.face^BACK,0u,0u,0.,0u);
    }
    atomicStore(&lines[p],n/2u);
    return vec4u(1u,0u,0u,n/2u);
}
fn placement_bin(tile:vec2u)->u32 {
    return (plane.bin_offset+bin_id(tile))*(1u+min(256u,g.count));
}
// Conservative instance lists for traced projections. Every verification
// ray bypasses this index, so a missing contributor is detectable.
@compute @workgroup_size(64)
fn bin_instances(@builtin(global_invocation_id) id:vec3u){
    plane=planes[id.z];
    if id.x>=g.count {return;}
    let i=g.first+id.x;
    if !present(i){return;}
    let item=child(i);
    let m=g.local*item.model;
    let box=occupied_box(i,item);
    let h=0.5*(box.hi-box.lo);
    let c=pixel((m*vec4f(item.lower+0.5*(box.lo+box.hi),1.)).xyz);
    let a=transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz));
    let r=(vec2f(dot(abs(a*plane.u.xyz),h),dot(abs(a*plane.v.xyz),h))+bin_pad(item))/plane.origin.w+0.01;
    let lo=vec2u(max(vec2f(),floor((c-r)/8.)));
    let hi=vec2u(ceil(clamp(c+r,vec2f(),vec2f(plane.size))/8.));
    for(var y=lo.y;y<hi.y;y++){
        for(var x=lo.x;x<hi.x;x++){
            let t=placement_bin(vec2u(x,y));
            let slot=atomicAdd(&bins[t],1u);
            if slot<min(256u,g.count) {atomicStore(&bins[t+1u+slot],i);}
            else if slot==min(256u,g.count){atomicAdd(&stats[counter(4u)],1u);}
        }
    }
}
fn trace_line(p:vec2u,mode:u32){
    let bin=vec3u(placement_bin(p/8u),0u,0u);
    let idx=address(p);
    let n=atomicLoad(&lines[idx]);
    let o=line_start(p);
    let d=-plane.eye.xyz;
    for(var i=0u;i<n;i++){
        let j=idx*16u+i;
        var s=spans[j];
        let seed=g.seed+(idx-plane.base)*61u+i*31337u;
        let a=probe(mode,bin,o+s.lo*d,d,s.hi-s.lo,seed,true);
        let b=probe(mode,bin,o+s.hi*d,-d,s.hi-s.lo,seed,true);
        s.alpha=a.coverage;
        s.rgba=a.rgba; s.shape=a.shape|(b.shape<<16u);
        s.back_rgba=b.rgba;
        spans[j]=s;
    }
}
@compute @workgroup_size(8,8)
fn trace_source(@builtin(global_invocation_id) id:vec3u){
    plane=planes[0];
    if all(id.xy<plane.size){trace_line(id.xy,4u);}
}

// The two unordered producers share the bit layout, footprint, slab
// intersection and optical model. The brick variant has one writer per
// image sample. Cell splats need additive reduction across fragments.
struct Cell { owner:u32, packed_xyz:u32, offset:u32, rank:u32 }
@group(0) @binding(22) var<storage,read_write> cell_list:array<Cell>;
@group(0) @binding(23) var<storage,read> splats:array<Cell>;
@group(0) @binding(24) var<storage,read_write> counts:array<atomic<u32>>;
@group(0) @binding(25) var<storage,read_write> bins2:array<vec2u>;
fn decode3(i:u32,dim:vec3u)->vec3u{return vec3u(i%dim.x,(i/dim.x)%dim.y,i/(dim.x*dim.y));}
fn header(i:u32,b:u32,dim:vec3u)->u32 {
    let base=coarse(i).x;
    if PACKED && GROUPED && (word(base)&8u)!=0u {
        return directory(base,dim,decode3(b,dim));
    }
    return base+select(0u,4u,PACKED)+3u*b;
}
fn record(i:u32,b:u32,bit:u32,rank:u32)->Cell {
    let item=child(i);
    let dim=item.dims/4u;
    let base=coarse(i).x;
    let xyz=4u*decode3(b,dim)+decode3(bit,vec3u(4u));
    var offset=base+3u*dim.x*dim.y*dim.z+(5u+(item.flags&1u))*rank;
    if PACKED {
        let info=descriptor(base);
        offset=base+info.z+(info.x>>8u)*rank-(info.x&1u);
    }
    return Cell(i,index_of(xyz,item.dims),offset,rank);
}
fn footprint(i:u32,xyz:vec3u,extent:f32)->vec4f {
    let item=child(i);
    let m=g.local*item.model;
    let c=pixel((m*vec4f(item.lower+(vec3f(xyz)+0.5*extent)*item.edge,1.)).xyz);
    let a=transpose(mat3x3f(m[0].xyz,m[1].xyz,m[2].xyz));
    let h=vec3f(0.5*extent*item.edge/plane.origin.w);
    let r=vec2f(dot(abs(a*plane.u.xyz),h),dot(abs(a*plane.v.xyz),h))+0.01;
    return vec4f(c-r,c+r);
}
@compute @workgroup_size(64)
fn compact_cells(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=g.first+group.x;
    if !present(i){return;}
    let dim=child(i).dims/4u;
    for(var b=lane;b<dim.x*dim.y*dim.z;b+=64u){
        let h=header(i,b,dim);
        if h==EMPTY {continue;}
        let mask=vec2u(word(h),word(h+1u));
        let n=countOneBits(mask.x)+countOneBits(mask.y);
        if n==0u {continue;}
        let slot=atomicAdd(&stats[1],n);
        if slot+n>arrayLength(&cell_list){atomicStore(&stats[5],1u);continue;}
        let first=word(h+2u);
        var rank=0u;
        for(var k=0u;k<2u;k++){
            var bits=mask[k];
            while bits!=0u {
                cell_list[slot+rank]=record(i,b,k*32u+firstTrailingBit(bits),first+rank);
                rank++;bits&=bits-1u;
            }
        }
    }
}
@compute @workgroup_size(1)
fn draw_args(){
    atomicStore(&stats[0],6u);
    if atomicLoad(&stats[5])!=0u {atomicStore(&stats[1],0u);}
}
fn bin_id(p:vec2u)->u32 {return p.x+p.y*((plane.size.x+7u)/8u);}
@compute @workgroup_size(64)
fn bin_bricks(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    plane=planes[0];
    let i=g.first+group.x;
    if !present(i){return;}
    let dim=child(i).dims/4u;
    for(var b=lane;b<dim.x*dim.y*dim.z;b+=64u){
        let h=header(i,b,dim);
        if h==EMPTY || (word(h)|word(h+1u))==0u {continue;}
        let rect=footprint(i,4u*decode3(b,dim),4.);
        let lo=vec2u(max(vec2f(),floor(rect.xy/8.)));
        let hi=vec2u(ceil(clamp(rect.zw,vec2f(),vec2f(plane.size))/8.));
        for(var y=lo.y;y<hi.y;y++){
            for(var x=lo.x;x<hi.x;x++){
                let t=bin_id(vec2u(x,y));
                let slot=atomicAdd(&counts[t],1u);
                if slot<plane.capacity {bins2[t*plane.capacity+slot]=vec2u(i,b);}
                else if slot==plane.capacity {atomicAdd(&stats[counter(4u)],1u);}
            }
        }
    }
}
struct Material { rgb:vec3f, diag:vec3f, off:vec3f, k:f32 }
fn material(c:Cell,d:vec3f)->Material {
    let i=c.owner;
    let item=child(i);
    let base=coarse(i).x;
    var flags=0u;
    var k=0.;
    if PACKED {
        let info=descriptor(base);
        flags=info.x;
        k=compact_rate(c.offset,c.rank,base,info,item,d);
    }else{k=rate(c.offset,item,d);}
    let color=select(c.offset,base+1u,(flags&1u)!=0u);
    let inv=item.inv*g.world;
    let l=transpose(mat3x3f(inv[0].xyz,inv[1].xyz,inv[2].xyz))*factor(c.offset,flags);
    let m=l*transpose(l);
    let scale=1./max(m[0].x+m[1].y+m[2].z,1e-20);
    return Material(unpack4x8unorm(word(color)).xyz,vec3f(m[0].x,m[1].y,m[2].z)*scale,
        vec3f(m[1].z,m[2].x,m[0].y)*scale,k);
}
struct Weight { rgb:vec3f, diag:vec3f, off:vec3f, tau:f32 }
fn sum_light(a:Weight,m:Material,t:f32)->Weight {
    return Weight(a.rgb+t*m.rgb,a.diag+t*m.diag,a.off+t*m.off,a.tau+t);
}
fn matrix(diag:vec3f,off:vec3f)->mat3x3f {
    return mat3x3f(vec3f(diag.x,off.z,off.y),vec3f(off.z,diag.y,off.x),vec3f(off.y,off.x,diag.z));
}
fn store_light(idx:u32,a:Weight) {
    if a.tau<=0. {return;}
    let alpha=1.-exp(-a.tau);
    let rgb=pack4x8unorm(vec4f(a.rgb/a.tau,alpha));
    var shape=0u;
    if dot(a.diag,vec3f(1.))>0. {shape=encode(matrix(a.diag/a.tau,a.off/a.tau));}
    spans[idx].alpha=alpha;
    spans[idx].rgba=rgb;spans[idx].back_rgba=rgb;
    spans[idx].shape=shape|(shape<<16u);
}
@compute @workgroup_size(8,8)
fn brick_source(@builtin(global_invocation_id) id:vec3u){
    plane=planes[0];
    if any(id.xy>=plane.size){return;}
    let p=address(id.xy);
    let n=atomicLoad(&lines[p]);
    if n==0u{return;}
    let t=bin_id(id.xy/8u);
    let count=atomicLoad(&counts[t]);
    if count>plane.capacity {return;}
    let start=g.world*vec4f(line_start(id.xy),1.);
    let dir=g.world*vec4f(-plane.eye.xyz,0.);
    var sums:array<Weight,16>;
    for(var j=0u;j<count;j++){
        let key=bins2[t*plane.capacity+j];
        let item=child(key.x);
        let o=(item.inv*start).xyz-item.lower;
        let v=(item.inv*dir).xyz;
        let speed=length(v);
        let d=v/speed;
        let dim=item.dims/4u;
        let pos=4u*decode3(key.y,dim);
        let bounds=slab(o-vec3f(pos)*item.edge,d,vec3f(4.*item.edge));
        if bounds.x>=bounds.y || bounds.y<=spans[p*16u].lo*speed ||
            bounds.x>=spans[p*16u+n-1u].hi*speed {continue;}
        let h=header(key.x,key.y,dim);
        var rank=word(h+2u);
        for(var k=0u;k<2u;k++){
            var bits=word(h+k);
            while bits!=0u {
                let bit=k*32u+firstTrailingBit(bits);
                bits&=bits-1u;
                let r=rank;rank++;
                let lo=vec3f(pos+decode3(bit,vec3u(4u)))*item.edge;
                let interval=slab(o-lo,d,vec3f(item.edge));
                if interval.x>=interval.y {continue;}
                let m=material(record(key.x,key.y,bit,r),d);
                for(var a=0u;a<n;a++){
                    let s=spans[p*16u+a];
                    let len=min(interval.y,s.hi*speed)-max(interval.x,s.lo*speed);
                    if len>0. {sums[a]=sum_light(sums[a],m,len*m.k);}
                }
            }
        }
    }
    for(var a=0u;a<n;a++){store_light(p*16u+a,sums[a]);}
}

struct Accumulator {
    tau:atomic<u32>,
    color:array<atomic<u32>,3>,
    diag:array<atomic<u32>,3>,
    off:array<atomic<i32>,3>,
}
@group(0) @binding(26) var<storage,read_write> acc:array<Accumulator>;
struct Rect {
    @builtin(position) pos:vec4f,
    @location(0) @interpolate(flat) slot:u32,
}
@vertex fn splat_cell(@builtin(vertex_index) id:u32,@builtin(instance_index) i:u32)->Rect {
    plane=planes[0];
    let corners=array<vec2f,6>(vec2f(),vec2f(1.,0.),vec2f(1.),vec2f(),vec2f(1.),vec2f(0.,1.));
    let c=splats[i];
    let bounds=footprint(c.owner,decode3(c.packed_xyz,child(c.owner).dims),1.);
    return Rect(clip(mix(bounds.xy,bounds.zw,corners[id])),i);
}
const SCALE:f32=65536.;
@fragment fn integrate_cell(in:Rect)->@location(0) f32 {
    plane=planes[0];
    let uv=vec2u(in.pos.xy);
    let p=address(uv);
    let n=atomicLoad(&lines[p]);
    if n==0u {return 0.;}
    let c=splats[in.slot];
    let item=child(c.owner);
    let start=g.world*vec4f(line_start(uv),1.);
    let dir=g.world*vec4f(-plane.eye.xyz,0.);
    let o=(item.inv*start).xyz-item.lower;
    let v=(item.inv*dir).xyz;
    let speed=length(v);
    let d=v/speed;
    let lo=vec3f(decode3(c.packed_xyz,item.dims))*item.edge;
    let interval=slab(o-lo,d,vec3f(item.edge));
    if interval.x>=interval.y {return 0.;}
    let m=material(c,d);
    for(var a=0u;a<n;a++){
        let j=p*16u+a;
        let s=spans[j];
        let len=min(interval.y,s.hi*speed)-max(interval.x,s.lo*speed);
        if len<=0. {continue;}
        let tau=len*m.k;
        let w=round(min(tau,16384.)*SCALE);
        if w==0. {continue;}
        let before=atomicAdd(&acc[j].tau,u32(w));
        // Leave signed headroom. Reject the entire projection on overflow.
        if tau>16384. || before>=0x40000000u {atomicStore(&stats[6],1u);}
        for(var k=0u;k<3u;k++){
            atomicAdd(&acc[j].color[k],u32(round(w*m.rgb[k])));
            atomicAdd(&acc[j].diag[k],u32(round(w*m.diag[k])));
            atomicAdd(&acc[j].off[k],i32(round(w*m.off[k])));
        }
    }
    return 0.;
}
@compute @workgroup_size(8,8)
fn resolve_cells(@builtin(global_invocation_id) id:vec3u){
    plane=planes[0];
    if any(id.xy>=plane.size){return;}
    let p=address(id.xy);
    let n=atomicLoad(&lines[p]);
    for(var a=0u;a<n;a++){
        let j=p*16u+a;
        var w:Weight;
        w.tau=f32(atomicLoad(&acc[j].tau))/SCALE;
        for(var k=0u;k<3u;k++){
            let e=vec3f(axis(k));
            w.rgb+=e*f32(atomicLoad(&acc[j].color[k]))/SCALE;
            w.diag+=e*f32(atomicLoad(&acc[j].diag[k]))/SCALE;
            w.off+=e*f32(atomicLoad(&acc[j].off[k]))/SCALE;
        }
        store_light(j,w);
    }
}
@compute @workgroup_size(8,8)
fn repair_cells(@builtin(global_invocation_id) id:vec3u){
    plane=planes[0];
    if all(id.xy<plane.size) && (atomicLoad(&stats[5])|atomicLoad(&stats[6]))!=0u {trace_line(id.xy,3u);}
}
@compute @workgroup_size(8,8)
fn repair_bins(@builtin(global_invocation_id) id:vec3u){
    plane=planes[0];
    if all(id.xy<plane.size) && atomicLoad(&counts[bin_id(id.xy/8u)])>plane.capacity {trace_line(id.xy,3u);}
}

// Four owner-checked taps per texel. Keep the weight separate from the
// observed alpha. An observed zero is useful evidence, a miss is not.
struct Evidence {
    values:array<u32,7>, unused:u32,
    rgb:vec3f, weight:f32, diag:vec3f, off:vec3f,
}
@group(0) @binding(27) var<storage,read_write> evidence:array<Evidence>;
@group(0) @binding(28) var direct_map:texture_2d<u32>;
@group(0) @binding(29) var painted:texture_storage_2d<rg32uint,write>;
@group(0) @binding(30) var full_map:texture_storage_2d<rgba32uint,write>;
fn moment(code:u32)->mat3x3f {
    let a=f32(code&63u)/63.-0.5;
    let b=f32((code>>6u)&63u)/63.-0.5;
    let xy=vec2f(a+b,a-b);
    let n=normalize(vec3f(xy,max(0.,1.-abs(xy.x)-abs(xy.y))));
    let r=f32(code>>12u)/45.;
    return matrix(n*n*(1.-3.*r)+r,n.yzx*n.zxy*(1.-3.*r));
}
fn in_range(idx:u32)->bool {return idx<atomicLoad(&stats[4])*g.side*g.side;}
@compute @workgroup_size(64)
fn gather_view(@builtin(global_invocation_id) id:vec3u){
    let idx=id.x;
    if !in_range(idx){return;}
    for(var layer=0u;layer<planes[0].layers;layer++){
        plane=planes[layer];
        gather_layer(idx);
    }
}
fn gather_layer(idx:u32) {
    let i=idx/(g.side*g.side);
    let q=faces[i];
    let t=tangents((q.w>>1u)&3u);
    let p=lattice(q);
    let u=axis(t.x);let v=axis(t.y);
    let a=point(p);let b=point(p+u);let c=point(p+v);let d=point(p+u+v);
    let st=(vec2f(f32(idx%g.side),f32((idx/g.side)%g.side))+0.5)/f32(g.side);
    let at=a*(1.-max(st.x,st.y))+d*min(st.x,st.y)+b*max(0.,st.x-st.y)+c*max(0.,st.y-st.x);
    let sign=select(-1.,1.,(q.w&1u)!=0u);
    let n=sign*select(cross(d-a,c-a),cross(b-a,d-a),st.x>st.y);
    let cosine=dot(n,plane.eye.xyz)/max(length(n),1e-9);
    let front=cosine>=0.;
    let uv=pixel(at)-0.5;
    let z=depth(at);
    var wsum=0.;
    var value=0.;
    var e:Evidence;
    if plane.view!=0u {e=evidence[idx];}
    let pitch=g.span/vec3f(g.dims);
    let tolerance=max(max(pitch.x,pitch.y),pitch.z)*0.85;
    for(var tap=0u;tap<4u;tap++){
        let xy=vec2i(floor(uv))+vec2i(i32(tap&1u),i32(tap>>1u));
        let ip=vec2u(xy);
        if any(ip>=plane.size) || any(xy<vec2i()) || abs(cosine)<0.025 {continue;}
        let px=address(ip);
        let count=atomicLoad(&lines[px]);
        var best=0.;
        var winner=0u;
        for(var j=0u;j<count;j++){
            let k=px*16u+j;
            let s=spans[k];
            let owner=select(s.back,s.front,front);
            let dz=abs(select(s.exit,s.entry,front)-z);
            var score=1.;
            if owner!=i {
                let other=faces[owner];
                if any(abs(vec3i(q.xyz)-vec3i(other.xyz))>vec3i(1)) || dz>=tolerance {continue;}
                // A common lattice vertex is required for cross-chart filtering.
                let axis_a=(q.w>>1u)&3u;
                let axis_b=(other.w>>1u)&3u;
                let l=lattice(other);
                if any(p>l+(vec3u(1u)-axis(axis_b))) || any(l>p+(vec3u(1u)-axis(axis_a))) {continue;}
                score=0.7*(1.-dz/tolerance);
            }
            if score>best {winner=k;best=score;}
        }
        if best==0. {continue;}
        let f=1.-abs(uv-vec2f(xy));
        let w=f.x*f.y*best*abs(cosine);
        let s=spans[winner];
        wsum+=w;
        value+=w*s.alpha;
        if s.alpha>0. {
            let m=moment(select(s.shape>>16u,s.shape&65535u,front));
            let mass=w*s.alpha;
            e.rgb+=mass*unpack4x8unorm(select(s.back_rgba,s.rgba,front)).xyz;
            e.diag+=mass*vec3f(m[0].x,m[1].y,m[2].z);
            e.off+=mass*vec3f(m[1].z,m[2].x,m[0].y);
            e.weight+=mass;
        }
    }
    e.values[plane.view]=pack2x16unorm(vec2f(value/max(wsum,1e-9),wsum));
    evidence[idx]=e;
    if wsum==0. {atomicAdd(&stats[counter(5u)],1u);}
    else if value==0. {atomicAdd(&stats[counter(6u)],1u);}
    var seen=false;
    for(var j=0u;j<=plane.view;j++){seen=seen || (e.values[j]>>16u)!=0u;}
    if !seen {atomicAdd(&stats[counter(7u)],1u);}
}
fn coord(i:u32)->vec2i{return vec2i(i32(i%g.width),i32(i/g.width));}
// How much light the views met on average, and how much of the texel they saw.
fn mean_coverage(e:Evidence)->vec2f {
    var sum=vec2f();
    for(var j=0u;j<=plane.view;j++){
        let data=unpack2x16unorm(e.values[j]);
        sum+=vec2f(data.x,1.)*data.y;
    }
    return vec2f(sum.x/max(sum.y,1e-9),sum.y);
}
// Coverage as a quadratic form in the direction toward the eye: its diagonal, then its
// yz, zx and xy terms.
struct Coverage { a:vec3f, off:vec3f }
fn fit(idx:u32,rich:bool)->vec4u {
    let e=evidence[idx];
    let mean=mean_coverage(e);
    var prior=vec3f(mean.x);
    var rgb=vec3f();
    var shape=0u;
    if plane.use_prior!=0u {
        let pair=textureLoad(direct_map,coord(idx),0);
        let v=unpack4x8unorm(pair.x);
        prior=vec3f(v.w,unpack4x8unorm(pair.y).xy);
        rgb=v.xyz;
        shape=pair.y>>16u;
        if mean.y==0. {return vec4u(pair.xy,0u,0u);}
    }
    if e.weight>0. {
        rgb=e.rgb/e.weight;
        shape=encode(matrix(e.diag/e.weight,e.off/e.weight));
    }
    let c=fit_coverage(e,rich,prior);
    return vec4u(pack4x8unorm(vec4f(rgb,c.a.x)),pack4x8unorm(vec4f(c.a.yz,0.,0.))|(shape<<16u),
        pack4x8snorm(vec4f(c.off,0.)),0u);
}
fn fit_coverage(e:Evidence,rich:bool,prior:vec3f)->Coverage {
    let diag_axes=array<vec3f,3>(vec3f(0.,0.,1.),vec3f(1.,0.,0.),vec3f(0.,1.,0.));
    var prob=vec3f();var weight=vec3f();
    var signs:array<vec3f,4>;
    for(var j=0u;j<=plane.view;j++){
        let data=unpack2x16unorm(e.values[j]);
        if j<3u {
            prob+=diag_axes[j]*data.x;
            weight+=diag_axes[j]*data.y;
        }else{
            let k=j-3u;
            let v=vec3f(1.,select(1.,-1.,(k&1u)!=0u),select(1.,-1.,(k&2u)!=0u));
            signs[k]=(2./3.)*v.yzx*v.zxy;
        }
    }
    // Axial terms have a diagonal normal matrix. Each oblique sample
    // adds one rank-one update. Bounded gradient steps with a ridge on
    // unseen directions and stronger shrinkage on the signed cross terms.
    let ridge=0.08;
    var a=(weight*prob+ridge*prior)/(weight+ridge);
    var off=vec3f();
    if plane.view>=3u {
        for(var iter=0u;iter<10u;iter++){
            var ga=weight*(a-prob)+ridge*(a-prior);
            var go=0.24*off;
            for(var j=3u;j<=plane.view;j++){
                let data=unpack2x16unorm(e.values[j]);
                let h=signs[j-3u];
                let err=data.y*(dot(a,vec3f(1./3.))+dot(h,off)-data.x);
                ga+=vec3f(err/3.);
                go+=h*err;
            }
            a=saturate(a-0.38*ga);
            if rich {off=clamp(off-0.38*go,vec3f(-1.),vec3f(1.));}
        }
    }
    return Coverage(a,off);
}
@compute @workgroup_size(64)
fn fit_axes(@builtin(global_invocation_id) id:vec3u){
    plane=planes[0];
    if in_range(id.x){textureStore(painted,coord(id.x),fit(id.x,false));}
}
@compute @workgroup_size(64)
fn fit_full(@builtin(global_invocation_id) id:vec3u){
    plane=planes[0];
    if in_range(id.x){textureStore(full_map,coord(id.x),fit(id.x,true));}
}

// Diagnostics only. Integrate the entire bounded line, including empty
// silhouette and gaps, then check every retained interval independently.
// No validation rays or readbacks are part of normal painting.
@group(0) @binding(31) var<storage,read_write> audit:array<vec4f>;
@compute @workgroup_size(8,8)
fn validate_source(@builtin(global_invocation_id) id:vec3u){
    plane=planes[0];
    if any(id.xy>=plane.size){return;}
    let p=address(id.xy);
    let n=atomicLoad(&lines[p]);
    let o=line_start(id.xy);
    let d=-plane.eye.xyz;
    let bounds=slab(o,d,g.span);
    var full=0.;
    if bounds.x<bounds.y {
        full=probe(3u,vec3u(),o+bounds.x*d,d,bounds.y-bounds.x,0u,false).coverage;
    }
    var transmit=1.;
    var err=0.;
    var peak=0.;
    for(var i=0u;i<n;i++){
        let s=spans[16u*p+i];
        let expected=probe(3u,vec3u(),o+s.lo*d,d,s.hi-s.lo,0u,false).coverage;
        transmit*=1.-expected;
        let diff=abs(s.alpha-expected);
        err+=diff;
        peak=max(peak,diff);
    }
    audit[p-plane.base]=vec4f(full,1.-transmit,err,peak);
}

// Assign one lane to each (line interval, candidate) intersection. Long
// lines through several separated surfaces no longer serialize their whole
// pixel tile. The two counters precede per-span links and a compact merge list.
struct Piece { hits:Events, tau:f32, near:f32, first:u32, padding:u32 }
struct Work { span:u32, owner:u32, next:u32, layer:u32, front:Piece, back:Piece }
@group(0) @binding(32) var<storage,read_write> heads:array<atomic<u32>>;
@group(0) @binding(33) var<storage,read_write> work:array<Work>;

fn emit_request(slot:u32,j:u32,i:u32,layer:u32){
    if slot>=arrayLength(&work) {
        if slot==arrayLength(&work){atomicAdd(&stats[2],1u);}
        return;
    }
    work[slot].span=j;
    work[slot].owner=i;
    work[slot].layer=layer;
    work[slot].next=atomicExchange(&heads[2u+j],1u+slot);
}
fn emit_merge(px:u32,segments:u32,first:u32) {
    let ids=2u+16u*plane.pixels;
    for(var k=0u;k<segments;k++){atomicStore(&heads[ids+first+k],16u*px+k);}
}
// Each record stores slab and box counts, the overall box, one (low, high)
// pair per slab, then the smaller boxes. These slab directions are not
// unit vectors. Keep their order identical to NORMALS in bounds.rs.
const NORMALS=array<vec3f,10>(
    vec3f(1.,0.,1.),vec3f(1.,0.,-1.),
    vec3f(1.,1.,0.),vec3f(1.,-1.,0.),vec3f(0.,1.,1.),vec3f(0.,1.,-1.),
    vec3f(1.,1.,1.),vec3f(1.,-1.,1.),vec3f(1.,1.,-1.),vec3f(1.,-1.,-1.),
);
// Keep the part of the ray inside every pair of diagonal planes.
// Expand each limit by the rounding margin from pad along each axis.
fn clip_slabs(at:u32,count:u32,o:vec3f,d:vec3f,pad:vec3f,interval:vec2f)->vec2f {
    var span=interval;
    for(var k=0u;k<count;k++){
        let n=NORMALS[k];
        let limits=bitcast<vec2f>(fields[at+4u+k])+vec2f(-1.,1.)*dot(abs(n),pad);
        let p=dot(n,o);
        let v=dot(n,d);
        if abs(v)<1e-8 {
            if p<limits.x || p>limits.y {return vec2f(1.,0.);}
            continue;
        }
        let t=(limits-p)/v;
        span=vec2f(max(span.x,min(t.x,t.y)),min(span.y,max(t.x,t.y)));
        if span.x>=span.y {break;}
    }
    return span;
}
// Set bit k if mesh interval k on this line overlaps [span.x, span.y].
fn overlapped(px:u32,segments:u32,span:vec2f)->u32 {
    var bits=0u;
    for(var k=0u;k<segments;k++){
        let j=16u*px+k;
        if spans[j].lo<span.y && spans[j].hi>span.x {bits|=1u<<k;}
    }
    return bits;
}
struct Requests {px:u32,segments:u32,count:u32,keys:array<u32,4>}
fn requests(id:vec3u,batched:bool)->Requests {
    var result:Requests;
    if any(id.xy>=plane.size) {return result;}
    let px=address(id.xy);
    let segments=atomicLoad(&lines[px]);
    if segments==0u {return result;}
    result.px=px;
    result.segments=segments;
    if !batched {emit_merge(px,segments,atomicAdd(&heads[1],segments));}
    for(var k=0u;k<segments;k++){atomicStore(&heads[2u+16u*px+k],0u);}
    let b=placement_bin(id.xy/8u);
    let n=atomicLoad(&bins[b]);
    let retry=n>min(256u,g.count);
    let count=select(n,g.count,retry);
    let origin=g.world*vec4f(line_start(id.xy),1.);
    let direction=g.world*vec4f(-plane.eye.xyz,0.);
    for(var j=0u;j<count;j++){
        var i=g.first+j;
        if !retry {i=atomicLoad(&bins[b+1u+j]);}
        else if !present(i){continue;}
        let item=child(i);
        let o=(item.inv*origin).xyz-item.lower;
        // Use a unit direction so this check and the tracer agree on rays
        // parallel to a face. Divide local distances by speed to get tile units.
        let local=(item.inv*direction).xyz;
        let speed=length(local);
        let d=local/speed;
        let extent=item.edge*vec3f(item.dims);
        // Conservative roundoff guard. The shared walker owns the exact
        // half-open slab at each transformed span endpoint.
        let pad=0.00001*(abs(o)+extent+abs(mat3x3f(item.inv[0].xyz,item.inv[1].xyz,item.inv[2].xyz)*origin.xyz)+abs(item.inv[3].xyz));
        let box=occupied_box(i,item);
        var interval=slab(o-box.lo+pad,d,box.hi-box.lo+2.*pad);
        if interval.x>=interval.y {continue;}

        // Trim the ray to the field's slabs. If smaller boxes exist, keep
        // only mesh intervals where the ray also passes through one of them.
        let at=bounds_record(i);
        var counts=vec2u();
        if at!=0u {counts=fields[at];}
        interval=clip_slabs(at,counts.x,o,d,pad,interval);
        if interval.x>=interval.y {continue;}
        var hits=overlapped(px,segments,interval/speed);
        if counts.y!=0u && hits!=0u {
            var inside=0u;
            for(var k=0u;k<counts.y && inside!=hits;k++){
                let part=box_at(at+4u+counts.x+3u*k);
                let range=slab(o-part.lo+pad,d,part.hi-part.lo+2.*pad);
                if range.x<range.y {inside|=hits&overlapped(px,segments,range/speed);}
            }
            hits=inside;
        }

        while hits!=0u {
            let k=firstTrailingBit(hits);
            hits&=hits-1u;
            let jx=16u*px+k;
            // The tail is unbounded. Reserve individual slots when the
            // four keys in registers fill, without leaving the collective.
            if batched && result.count<4u {
                result.keys[result.count]=((i-g.first)<<4u)|k;
                result.count++;
            }else{
                emit_request(atomicAdd(&heads[0],1u),jx,i,id.z);
            }
        }
    }
    return result;
}
@compute @workgroup_size(8,8)
fn queue_rays(@builtin(global_invocation_id) id:vec3u) {
    plane=planes[id.z];
    report_pairs(pair_pixel(id));
    _=requests(id,false);
}
fn piece(i:u32,o:vec3f,d:vec3f,end:f32,seed:u32)->Piece {
    let item=child(i);
    let local=(item.inv*(g.world*vec4f(d,0.))).xyz;
    let speed=length(local);
    let ray=Ray((item.inv*(g.world*vec4f(o,1.))).xyz,local/speed);
    let bound=RayBounds(vec3f(),item.edge*vec3f(item.dims),end*speed);
    var events=Events(vec4u(EMPTY),vec4f(end*speed));
    transfer=Transfer(0.,end*speed,EMPTY);
    _=walk(i,item,ray,bound,seed^(item.seed*0x9e3779b9u),coarse(i).x,true,&events);
    events.distances/=speed;
    return Piece(events,transfer.tau,transfer.first/speed,transfer.offset,0u);
}
@compute @workgroup_size(64)
fn trace_jobs(@builtin(global_invocation_id) id:vec3u) {
    let count=atomicLoad(&heads[0]);
    if count>arrayLength(&work) {return;}
    let n=planes[0].pixels;
    if id.x>=n {return;}
    for(var job=id.x;job<count;job+=n){
        let j=work[job].span;
        let i=work[job].owner;
        plane=planes[work[job].layer];
        let px=j/16u-plane.base;
        let o=line_start(vec2u(px%plane.size.x,px/plane.size.x));
        let d=-plane.eye.xyz;
        let lo=spans[j].lo; let hi=spans[j].hi;
        let seed=g.seed+px*61u+(j%16u)*31337u;
        work[job].front=piece(i,o+lo*d,d,hi-lo,seed);
        work[job].back=piece(i,o+hi*d,-d,hi-lo,seed);
    }
}

// For diagnostics, use two spare counters. Add queued rays to word 0
// and rays that hit material to word 1. Skip both counts for a batch
// that overflowed the queue.
@compute @workgroup_size(64)
fn count_jobs(@builtin(global_invocation_id) id:vec3u) {
    let count=atomicLoad(&heads[0]);
    if count>arrayLength(&work) {return;}
    let n=planes[0].pixels;
    if id.x>=n {return;}
    var totals=vec2u();
    for(var job=id.x;job<count;job+=n){
        totals+=vec2u(1u,u32(work[job].front.tau>0. || work[job].back.tau>0.));
    }
    if totals.x!=0u {atomicAdd(&stats[0],totals.x);}
    if totals.y!=0u {atomicAdd(&stats[1],totals.y);}
}

fn resolve_side(head:u32,end:f32,back:bool)->Sample {
    var depths=vec4f(end);
    var records=vec4u(EMPTY);
    var owners=vec4u();
    var near=end;
    var first=EMPTY;
    var owner=0u;
    var tau=0.;
    var link=head;
    while link!=0u {
        let slot=link-1u;
        let i=work[slot].owner;
        link=work[slot].next;
        var v:Piece;
        if back {v=work[slot].back;} else {v=work[slot].front;}
        tau+=v.tau;
        if v.first==EMPTY {continue;}
        if v.near<near || (v.near==near && i<owner) {
            near=v.near; first=v.first; owner=i;
        }
        let win=(v.hits.offsets!=vec4u(EMPTY))&((v.hits.distances<depths)|((v.hits.distances==depths)&(vec4u(i)<owners)));
        depths=select(depths,v.hits.distances,win);
        records=select(records,v.hits.offsets,win);
        owners=select(owners,vec4u(i),win);
    }
    return finish_probe(1.-exp(-tau),near,first,owner,records,owners);
}
@compute @workgroup_size(64)
fn merge_jobs(@builtin(global_invocation_id) id:vec3u) {
    let pixels=planes[0].pixels;
    if id.x>=pixels {return;}
    // A full queue invalidates every partial result in this batch.
    // Retry each pixel against the original bins, preserving the seed.
    if atomicLoad(&heads[0])>arrayLength(&work) {
        for(var layer=0u;layer<planes[0].layers;layer++){
            plane=planes[layer];
            let p=id.x-plane.base;
            if p<plane.size.x*plane.size.y {
                trace_line(vec2u(p%plane.size.x,p/plane.size.x),4u);
                return;
            }
        }
        return;
    }
    let count=atomicLoad(&heads[1]);
    for(var k=id.x;k<count;k+=pixels) {
        let j=atomicLoad(&heads[2u+16u*pixels+k]);
        let head=atomicLoad(&heads[2u+j]);
        if head==0u {continue;}
        let end=spans[j].hi-spans[j].lo;
        let a=resolve_side(head,end,false);
        let b=resolve_side(head,end,true);
        spans[j].alpha=a.coverage;
        spans[j].rgba=a.rgba; spans[j].shape=a.shape|(b.shape<<16u);
        spans[j].back_rgba=b.rgba;
    }
}
