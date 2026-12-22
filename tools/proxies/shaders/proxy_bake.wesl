// Direct integration from the same resident instance, field and word
// buffers as the renderer. Never read a parent voxel field or CPU mesh.
import package::scene::Instance;
import package::render::{items,word,PACKED,EMPTY,Events,Ray,RayBounds,walk,factor,transfer,Transfer};
import package::proxy_common::{Grid,axis,index_of,chart_coord,tangents,lattice};
import pecania::field::binary_nets::binary_net;

@group(0) @binding(0) var<uniform> g:Grid;
@group(0) @binding(1) var<storage,read> fields:array<vec2u>;
// One (first, count) pair per placement, pointing into the same buffer
// at the sorted list of (field word offset, mip shift from item) pairs.
// The coarsest entry packs the mip shift into the low five bits.
fn present(i:u32)->bool {
    let list=fields[i];
    if list.y==0u || list.x>=arrayLength(&fields) || list.y>arrayLength(&fields)-list.x {return false;}
    return (fields[list.x+list.y-1u].y>>5u)<arrayLength(&fields);
}
// Read the coarsest level's word offset and relative mip shift.
fn coarse(i:u32)->vec2u {
    let list=fields[i];
    let entry=fields[list.x+list.y-1u];
    return vec2u(entry.x,entry.y&31u);
}
// The upper bits index the field's shared bounds in this buffer.
// Zero means there is no record.
fn bounds_record(i:u32)->u32 {
    let list=fields[i];
    return fields[list.x+list.y-1u].y>>5u;
}
// Both corners are relative to item.lower. The box encloses whole cells.
struct Box { lo:vec3f, hi:vec3f }
// Read the low and high limits for X, Y and Z from three consecutive pairs.
fn box_at(at:u32)->Box {
    let x=bitcast<vec2f>(fields[at]);
    let y=bitcast<vec2f>(fields[at+1u]);
    let z=bitcast<vec2f>(fields[at+2u]);
    return Box(vec3f(x.x,y.x,z.x),vec3f(x.y,y.y,z.y));
}
// Expand bins by a margin in tile units. World coordinates lose precision
// farther from the origin, so distant placements need more room.
fn bin_pad(item:Instance)->f32 {
    return 0.000001*(dot(abs(g.world[3].xyz),vec3f(1.))+dot(abs(item.model[3].xyz),vec3f(1.)));
}
// Use the box around occupied cells, or the full grid if bounds are absent.
// Only use this box to reject rays. Start tracing at the grid edge because
// rounding at a different entry point can change which cells a ray visits.
fn occupied_box(i:u32,item:Instance)->Box {
    let at=bounds_record(i);
    if at==0u {return Box(vec3f(),item.edge*vec3f(item.dims));}
    return box_at(at+1u);
}
fn child(i:u32)->Instance {
    var item=items[i];
    let scale=1u<<coarse(i).y;
    item.dims=4u*((item.dims/4u+vec3u(scale-1u))/scale);
    item.edge*=f32(scale);
    return item;
}
// Bindings 2 and 3 come from render::items and render::blocks.
@group(0) @binding(4) var<storage,read_write> bins:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> mask:array<u32>;
@group(0) @binding(6) var<storage,read_write> points:array<vec4f>;
@group(0) @binding(7) var<storage,read_write> quads:array<vec4u>;
// Words 0..4 indexed draw, 5 chart count, 6 errors, 7 accepted patches,
// 8..10 indirect dispatch XYZ. Only publish enables the indexed draw.
@group(0) @binding(8) var<storage,read_write> control:array<atomic<u32>>;
@group(0) @binding(9) var<storage,read_write> indices:array<u32>;
@group(0) @binding(10) var output_map:texture_storage_2d<rg32uint,write>;
@group(0) @binding(11) var surface:texture_2d<u32>;
@group(0) @binding(12) var<storage,read_write> pages:array<vec2u>;

fn bin(k:u32,p:vec3u)->u32 {
    let t=tangents(k);
    let offset=select(0u,g.dims.y*g.dims.z,k>0u)+select(0u,g.dims.z*g.dims.x,k>1u);
    return offset+p[t.x]+g.dims[t.x]*p[t.y];
}
// Only the counts require a clear. Entries past each count stay unread.
fn slot_at(b:u32,j:u32)->u32 {
    let headers=g.dims.x*g.dims.y+g.dims.y*g.dims.z+g.dims.z*g.dims.x;
    return headers+b*g.capacity+j;
}

@compute @workgroup_size(64)
fn bin_children(@builtin(global_invocation_id) id:vec3u) {
    if id.x>=g.count {return;}
    let i=g.first+id.x;
    // No partially populated tile. The host can keep its previous mesh
    // while a new generation waits for the complete resident list.
    if !present(i) {atomicOr(&control[6],2u);return;}
    let item=child(i);
    let m=g.local*item.model;
    let box=occupied_box(i,item);
    let h=0.5*(box.hi-box.lo);
    let c=(m*vec4f(item.lower+0.5*(box.lo+box.hi),1.)).xyz;
    let r=abs(m[0].xyz)*h.x+abs(m[1].xyz)*h.y+abs(m[2].xyz)*h.z+bin_pad(item);
    let scale=vec3f(g.dims)/g.span;
    let low=floor((c-r)*scale-0.0001);
    let high=ceil((c+r)*scale+0.0001);
    if any(high<=vec3f()) || any(low>=vec3f(g.dims)){return;}
    let lo=vec3u(max(low,vec3f()));
    let hi=vec3u(min(high,vec3f(g.dims)));
    for(var k=0u;k<3u;k++){
        let uv=tangents(k);
        for(var y=lo[uv.y];y<hi[uv.y];y++){
            for(var x=lo[uv.x];x<hi[uv.x];x++){
                let b=bin(k,x*axis(uv.x)+y*axis(uv.y));
                let slot=atomicAdd(&bins[b],1u);
                if slot<g.capacity {atomicStore(&bins[slot_at(b,slot)],i);}
            }
        }
    }
}

fn encode(m:mat3x3f)->u32 {
    var n=m[0];
    if dot(m[1],m[1])>dot(n,n) {n=m[1];}
    if dot(m[2],m[2])>dot(n,n) {n=m[2];}
    for(var i=0u;i<6u;i++){n=normalize(m*n);}
    if n.z<0. {n=-n;}
    let spread=clamp(1.5*(1.-dot(n,m*n)),0.,1.);
    n/=dot(abs(n),vec3f(1.));
    let xy=vec2u(round((0.5+0.5*vec2f(n.x+n.y,n.x-n.y))*63.));
    return xy.x|(xy.y<<6u)|(u32(round(15.*spread))<<12u);
}

struct Sample {
    coverage:f32, near:f32, rgba:u32, shape:u32,
}
// Compute exact attenuation per axis ray. Four competing optical samples
// approximate the conditional first-hit colour and transformed SGGX moment.
// A rare event still has a valid first material if all four samples miss.
fn probe(k:u32,p:vec3u,o:vec3f,d:vec3f,end:f32,seed:u32,material:bool)->Sample {
    // Axis charts use the support bins, verification and overflow retry
    // scan every child (3), projected rays have a separate 8x8 list (4).
    let projected=k==4u;
    let b=select(bin(min(k,2u),p),p.x,projected);
    var n=0u;
    if k!=3u {n=atomicLoad(&bins[b]);}
    let fallback=k==3u || n>select(g.capacity,min(256u,g.count),projected);
    let count=select(n,g.count,fallback);
    var depths=vec4f(end);
    var records=vec4u(EMPTY);
    var owners=vec4u();
    var near=end;
    var first=EMPTY;
    var owner=0u;
    var tau=0.;
    let origin=g.world*vec4f(o,1.);
    let direction=g.world*vec4f(d,0.);
    for(var j=0u;j<count;j++){
        var i=g.first+j;
        if !fallback {i=atomicLoad(&bins[select(slot_at(b,j),b+1u+j,projected)]);}
        else if !present(i){continue;}
        let item=child(i);
        let local=(item.inv*direction).xyz;
        let speed=length(local);
        // The shared walker expects unit directions in specimen space.
        // Convert both the opaque stop and all competing distances.
        let ray=Ray((item.inv*origin).xyz,local/speed);
        let bound=RayBounds(vec3f(),item.edge*vec3f(item.dims),end*speed);
        var events=Events(vec4u(EMPTY),vec4f(end*speed));
        transfer=Transfer(0.,end*speed,EMPTY);
        _=walk(i,item,ray,bound,seed^(item.seed*0x9e3779b9u),coarse(i).x,material,&events);
        tau+=transfer.tau;
        if !material {continue;}
        if transfer.offset==EMPTY {continue;}
        transfer.first/=speed;
        events.distances/=speed;
        if transfer.first<near || (transfer.first==near && i<owner) {
            near=transfer.first; first=transfer.offset; owner=i;
        }
        let win=(events.offsets!=vec4u(EMPTY))&((events.distances<depths)|((events.distances==depths)&(vec4u(i)<owners)));
        depths=select(depths,events.distances,win);
        records=select(records,events.offsets,win);
        owners=select(owners,vec4u(i),win);
    }
    let a=1.-exp(-tau);
    if !material {return Sample(a,near,0u,0u);}
    return finish_probe(a,near,first,owner,records,owners);
}
fn finish_probe(a:f32,near:f32,first:u32,owner:u32,hits:vec4u,sources:vec4u)->Sample {
    if first==EMPTY {return Sample(a,near,0u,0u);}
    var records=hits;
    var owners=sources;
    if all(records==vec4u(EMPTY)) {records.x=first;owners.x=owner;}
    var rgb=vec3f();
    var moment=mat3x3f();
    var mass=0.;
    for(var j=0u;j<4u;j++){
        if records[j]==EMPTY {continue;}
        let i=owners[j];
        let item=child(i);
        let base=coarse(i).x;
        let flags=select(0u,word(base),PACKED);
        let color=select(records[j],base+1u,(flags&1u)!=0u);
        rgb+=unpack4x8unorm(word(color)).rgb;
        let inv=item.inv*g.world;
        let l=transpose(mat3x3f(inv[0].xyz,inv[1].xyz,inv[2].xyz))*factor(records[j],flags);
        let m=l*transpose(l);
        moment+=m*(1./(m[0].x+m[1].y+m[2].z));
        mass+=1.;
    }
    return Sample(a,near,pack4x8unorm(vec4f(rgb/mass,a)),encode(moment*(1./mass)));
}

fn tri(at:u32,a:u32,b:u32,c:u32,positive:bool) {
    indices[at]=a;
    indices[at+1u]=select(c,b,positive);
    indices[at+2u]=select(b,c,positive);
}

// Independent scratch for proposals. The original lattice is kept until
// every incident face has had a chance to veto an unsafe displacement.
@group(0) @binding(13) var<storage,read_write> distance_codes:array<u32>;
@group(0) @binding(14) var<storage,read_write> trial:array<vec4f>;
@group(0) @binding(15) var<storage,read_write> locked:array<atomic<u32>>;
fn inward()->bool{return g.reserved.y!=0.;}
fn occupied(p:vec3u)->bool {
    return all(p<g.dims) && (mask[index_of(p,g.dims)]&1u)!=0u;
}
@compute @workgroup_size(4,4,4)
fn support(@builtin(global_invocation_id) p:vec3u){
    if any(p>=g.dims){return;}
    if (atomicLoad(&control[6])&2u)!=0u {mask[index_of(p,g.dims)]=0u;return;}
    let pitch=g.span/vec3f(g.dims);
    var mass=0.;
    var code=0u;
    for(var k=0u;k<3u;k++){
        let d=vec3f(axis(k));
        let o=(vec3f(p)+0.5-0.5*d)*pitch;
        let a=probe(k,p,o,d,pitch[k],0u,false).coverage;
        mass+=a;
        if inward(){
            // Ten bits of sqrt(blocked fraction) per axis, plus occupancy.
            code|=u32(round(1023.*sqrt(saturate(a))))<<(1u+10u*k);
        }else if mass>3.*g.threshold {break;}
    }
    mask[index_of(p,g.dims)]=code|u32(mass>3.*g.threshold);
}
fn tau(p:vec3u,k:u32)->f32{
    let a=f32((mask[index_of(p,g.dims)]>>(1u+10u*k))&1023u)/1023.;
    return -log(max(1e-7,1.-a*a));
}
fn quantile(p:vec3u,k:u32,step:vec3u)->u32{
    // Thin runs and entirely transparent directions do not contribute.
    if !occupied(p+step) || !occupied(p+2u*step) {return 0u;}
    var total=0.;
    var count=0u;
    while count<g.dims[k] && occupied(p+count*step) {
        total+=tau(p+count*step,k);
        count++;
        if total>=12. {break;}
    }
    if total<0.08 {return 0u;}
    let wanted=-log(1.-0.2*(1.-exp(-total)));
    // Clamp to 0.35 cells and 10% of the run, so the second scan can
    // never leave the first cell. Assume uniform extinction in that cell.
    let shift=min(min(0.35,0.10*f32(count)),wanted/max(1e-8,tau(p,k)));
    return min(31u,u32(round(shift*(31./0.35))));
}
@compute @workgroup_size(4,4,4)
fn distances(@builtin(global_invocation_id) p:vec3u) {
    if !occupied(p) {return;}
    var six=0u;
    for(var j=0u;j<6u;j++){
        let k=j/2u;
        let step=select(axis(k),vec3u()-axis(k),(j&1u)!=0u);
        if !occupied(p-step){six|=quantile(p,k,step)<<(5u*j);}
    }
    distance_codes[index_of(p,g.dims)]=six;
}
fn gather(p:vec3u,m:u32)->vec3f{
    var delta=vec3f();
    var count=0u;
    for(var k=0u;k<3u;k++){
        let e=axis(k);
        let t=tangents(k);
        for(var i=0u;i<4u;i++){
            let lo=(i&1u)*axis(t.x)+(i>>1u)*axis(t.y);
            let o=lo.x+2u*lo.y+4u*lo.z;
            let a=((m>>o)&1u)!=0u;
            let b=((m>>(o+(1u<<k)))&1u)!=0u;
            if a==b {continue;}
            let cell=p-vec3u(1u)+lo+select(e,vec3u(),a);
            let tag=2u*k+u32(a);
            let code=(distance_codes[index_of(cell,g.dims)]>>(5u*tag))&31u;
            delta+=select(1.,-1.,a)*f32(code)*vec3f(e);
            count++;
        }
    }
    return delta*(0.35/31.)/f32(max(1u,count));
}
@compute @workgroup_size(4,4,4)
fn net_points(@builtin(global_invocation_id) p:vec3u){
    if any(p>g.dims){return;}
    var pos=vec3f(p);
    var delta=vec3f();
    if all(p>vec3u()) && all(p<g.dims){
        var m=0u;
        for(var i=0u;i<8u;i++){
            let b=vec3u(i,i>>1u,i>>2u)&vec3u(1u);
            m|=(mask[index_of(p-vec3u(1u)+b,g.dims)]&1u)<<i;
        }
        pos+=binary_net(m).position-0.5;
        if inward() && m!=0u && m!=255u {delta=gather(p,m);}
    }
    let ix=index_of(p,g.dims+1u);
    points[ix]=vec4f(pos/vec3f(g.dims)*g.span,1.);
    if inward(){
        let shifted=clamp(pos+delta,vec3f(p)-0.45,vec3f(p)+0.45);
        trial[ix]=vec4f(shifted/vec3f(g.dims)*g.span,1.);
        atomicStore(&locked[ix],0u);
    }
}
fn safe(a:u32,b:u32,c:u32,axis_id:u32)->bool {
    let p=points[a].xyz; let q=points[b].xyz; let r=points[c].xyz;
    let old=cross(q-p,r-p);
    // A neighboring veto may restore any subset of a triangle's points.
    // Test every subset to avoid needing an iterative repair loop.
    for(var i=1u;i<8u;i++){
        let x=select(p,trial[a].xyz,(i&1u)!=0u);
        let y=select(q,trial[b].xyz,(i&2u)!=0u);
        let z=select(r,trial[c].xyz,(i&4u)!=0u);
        let next=cross(y-x,z-x);
        if next[axis_id]<=0. || dot(old,next)<=0.1*dot(old,old){return false;}
    }
    return true;
}
@compute @workgroup_size(4,4,4)
fn guard_faces(@builtin(global_invocation_id) p:vec3u){
    if !occupied(p){return;}
    for(var j=0u;j<6u;j++){
        let k=j/2u;
        let sign=j&1u;
        let step=select(vec3u()-axis(k),axis(k),sign==1u);
        if occupied(p+step){continue;}
        let t=tangents(k);
        let a=index_of(p+sign*axis(k),g.dims+1u);
        let u=index_of(axis(t.x),g.dims+1u);
        let v=index_of(axis(t.y),g.dims+1u);
        if !safe(a,a+u,a+u+v,k) || !safe(a,a+u+v,a+v,k){
            atomicStore(&locked[a],1u); atomicStore(&locked[a+u],1u);
            atomicStore(&locked[a+v],1u); atomicStore(&locked[a+u+v],1u);
        }
    }
}
@compute @workgroup_size(4,4,4)
fn apply_points(@builtin(global_invocation_id) p:vec3u){
    if any(p>g.dims){return;}
    let ix=index_of(p,g.dims+1u);
    if atomicLoad(&locked[ix])==0u {points[ix]=trial[ix];}
}
// One aligned 4x4 patch per invocation. Compact only exposed faces.
// Aligning patches and preserving their perimeters permits independent edits.
fn page_id(id:vec3u)->u32 {
    return id.x+id.y*(g.dims.x*g.dims.y*g.dims.z/16u);
}
fn outside(id:vec3u)->bool{return id.x>=g.dims.x*g.dims.y*g.dims.z/16u;}
@compute @workgroup_size(64)
fn allocate(@builtin(global_invocation_id) id:vec3u) {
    if outside(id){return;}
    let k=id.y/2u;
    let t=tangents(k);
    let cols=g.dims[t.x]/4u;
    let rows=g.dims[t.y]/4u;
    let u=axis(t.x);
    let v=axis(t.y);
    let p=axis(k)*(id.x/(cols*rows))+4u*(u*(id.x%cols)+v*((id.x/cols)%rows));
    let step=select(vec3u()-axis(k),axis(k),(id.y&1u)!=0u);
    var bits=0u;
    for(var j=0u;j<16u;j++){
        let q=p+u*(j%4u)+v*(j/4u);
        if occupied(q) && !occupied(q+step){bits|=1u<<j;}
    }
    let n=countOneBits(bits);
    let page=page_id(id);
    pages[page]=vec2u();
    if n==0u {return;}
    let first=atomicAdd(&control[5],n);
    if first+n>g.budget {
        atomicOr(&control[6],1u);
        return;
    }
    pages[page]=vec2u(first,n);
    let tag=id.y|select(0u,8u,n==16u);
    for(var j=0u;j<n;j++){
        let i=firstTrailingBit(bits);
        bits&=bits-1u;
        quads[first+j]=vec4u(p+u*(i%4u)+v*(i/4u),tag);
    }
}

@compute @workgroup_size(1)
fn prepare_maps(){
    let count=atomicLoad(&control[5]);
    // Skip all work on overflow. The caller keeps the individual fields.
    mask[g.dims.x*g.dims.y*g.dims.z]=count;
    let groups=select(count,(count*g.side*g.side+63u)/64u,inward());
    atomicStore(&control[8],select(groups,0u,atomicLoad(&control[6])!=0u));
    atomicStore(&control[9],1u);
    atomicStore(&control[10],1u);
}

// At the actual chart position, select the contiguous support interval
// intersected by the axial line. A position just outside the support
// can still be on the smoothed surface. Look one cell either way.
fn through(at:vec3f, k:u32, normal:vec3f, seed:u32) -> Sample {
    let pitch=g.span/vec3f(g.dims);
    let col=vec3u(clamp(floor(at/pitch),vec3f(),vec3f(g.dims)-1.));
    let unit=axis(k);
    let plus=normal[k]>=0.;
    let off=select(vec3u()-unit,unit,plus);
    var mid=col;
    if !occupied(mid) {
        if occupied(col-off){mid=col-off;}
        else if occupied(col+off){mid=col+off;}
        else {return Sample(0.,0.,0u,0u);}
    }
    var lo=mid; var hi=mid;
    while occupied(lo-unit) {lo-=unit;}
    while occupied(hi+unit) {hi+=unit;}
    let a=max(0.,f32(lo[k])-0.35)*pitch[k];
    let b=min(f32(g.dims[k]),f32(hi[k])+1.35)*pitch[k];
    let origin=select(at,vec3f(select(a,b,plus)),unit==vec3u(1u));
    let d=select(vec3f(unit),-vec3f(unit),plus);
    return probe(k,col,origin,d,b-a,seed,true);
}

@compute @workgroup_size(16)
fn charts(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=group.x;
    let q=quads[i];
    let k=(q.w>>1u)&3u;
    let t=tangents(k);
    let step=select(axis(k),vec3u()-axis(k),(q.w&1u)!=0u);
    let d=select(vec3f(axis(k)),-vec3f(axis(k)),(q.w&1u)!=0u);
    let pitch=g.span/vec3f(g.dims);
    var run=1u;
    while run<g.dims[k] && occupied(q.xyz+run*step){run++;}
    let length=f32(run)*pitch[k];
    for(var j=lane;j<g.side*g.side;j+=16u){
        let st=(vec2f(f32(j%g.side),f32(j/g.side))+0.5)/f32(g.side);
        let o=(vec3f(lattice(q))+vec3f(axis(t.x))*st.x+vec3f(axis(t.y))*st.y)*pitch;
        // Seed comes from the logical face. Allocation order is arbitrary.
        let key=g.seed+index_of(q.xyz,g.dims)*31337u+(q.w&7u)*61u+j;
        let s=probe(k,q.xyz,o,d,length,key,true);
        let depth=u32(round(65535.*clamp(s.near/g.span[k],0.,1.)));
        textureStore(output_map,chart_coord(i,st,g.side,g.width),vec4u(s.rgba,depth|(s.shape<<16u),0u,0u));
    }
}

fn directional_chart(i:u32,j:u32){
    let q=quads[i];
    let k=(q.w>>1u)&3u;
    let t=tangents(k);
    let p=lattice(q);
    let u=axis(t.x);let v=axis(t.y);
    let p0=vertex(p); let p1=vertex(p+u);let p2=vertex(p+v);let p3=vertex(p+u+v);
    let sign=select(-1.,1.,(q.w&1u)!=0u);
    let st=(vec2f(f32(j%g.side),f32(j/g.side))+0.5)/f32(g.side);
    let at=p0*(1.-max(st.x,st.y))+p3*min(st.x,st.y)+p1*max(0.,st.x-st.y)+p2*max(0.,st.y-st.x);
    let n=sign*select(cross(p3-p0,p2-p0),cross(p1-p0,p3-p0),st.x>st.y);
    let key=g.seed+index_of(q.xyz,g.dims)*31337u+(q.w&7u)*61u+j;
    var alpha=vec3f();
    var best=Sample(0.,0.,0u,0u);
    var rgb=vec3f();
    for(var h=0u;h<3u;h++){
        // Tangent lines on an exact support plane must resolve on
        // the interior side of the half-open cell boundary.
        let push=(g.span/vec3f(g.dims))*0.001*n/max(length(n),1e-10);
        let start=clamp(at-push,vec3f(),g.span-1e-5);
        let s=through(start,h,n,key);
        alpha+=s.coverage*vec3f(axis(h));
        rgb+=s.coverage*unpack4x8unorm(s.rgba).xyz;
        if s.coverage>best.coverage{best=s;}
    }
    rgb/=max(dot(alpha,vec3f(1.)),1e-8);
    let word0=pack4x8unorm(vec4f(rgb,alpha.x));
    let word1=pack4x8unorm(vec4f(alpha.yz,0.,0.))|(best.shape<<16u);
    textureStore(output_map,chart_coord(i,st,g.side,g.width),vec4u(word0,word1,0u,0u));
}
@compute @workgroup_size(64)
fn inward_charts(@builtin(global_invocation_id) id:vec3u){
    let n=g.side*g.side;
    let i=id.x/n;
    if i>=mask[g.dims.x*g.dims.y*g.dims.z]{return;}
    directional_chart(i,id.x%n);
}
fn corner_id(p:vec2u)->u32 {
    let a=min(p,vec2u(3u));
    let c=p-a;
    return (a.x+4u*a.y)*4u+c.x+2u*c.y;
}
fn ring(i:u32)->vec2u{
    let t=i&3u;
    switch (i/4u)%4u {
        case 0u:{return vec2u(t,0u);}
        case 1u:{return vec2u(4u,t);}
        case 2u:{return vec2u(4u-t,4u);}
        default:{return vec2u(0u,4u-t);}
    }
}
fn vertex(p:vec3u)->vec3f{return points[index_of(p,g.dims+1u)].xyz;}

// Candidate is a 16-triangle fan in the original chart coordinate system.
// Sample the piecewise-linear fan at an arbitrary chart address.
fn fan(p:vec3u,u:vec3u,v:vec3u,st:vec2f)->vec3f{
    let centre=vertex(p+2u*(u+v));
    let d=st-2.;
    let r=max(abs(d.x),abs(d.y))*0.5;
    if r<=1e-6 {return centre;}
    let edge=clamp(d/r+2.,vec2f(),vec2f(4.));
    let low=vec2u(floor(edge+0.000001));
    let high=min(vec2u(ceil(edge-0.000001)),vec2u(4u));
    let a=vertex(p+low.x*u+low.y*v);
    let b=vertex(p+high.x*u+high.y*v);
    let f=clamp(edge-vec2f(low),vec2f(),vec2f(1.));
    return mix(centre,mix(a,b,max(f.x,f.y)),r);
}
fn screen_error(delta:vec3f,eye:vec3f)->f32{
    let z=dot(delta,eye);
    return length(delta-eye*z)+0.25*abs(z);
}
// Compare projected movement of covered material against its original
// first occupied depth in five directions. The material map itself stays
// fixed. This local surrogate is checked independently by the CPU study.
fn accept(first:u32)->bool{
    let q=quads[first];
    let k=(q.w>>1u)&3u;
    let t=tangents(k);
    let u=axis(t.x);
    let v=axis(t.y);
    let p=lattice(q);
    let pitch=g.span/vec3f(g.dims);
    let a=vec3f(axis(k))*select(-1.,1.,(q.w&1u)!=0u);
    let f=(f32(g.side/2u)+0.5)/f32(g.side);
    // Reject a fold in the dominant projection. The block perimeter
    // never moves, so adjacent independently chosen patches still match.
    let centre=vertex(p+2u*(u+v));
    for(var j=0u;j<16u;j++){
        let lo=ring(j);
        let hi=ring(j+1u);
        let b=vertex(p+lo.x*u+lo.y*v)-centre;
        let c=vertex(p+hi.x*u+hi.y*v)-centre;
        if dot(cross(b,c),vec3f(axis(k)))<=0. {return false;}
    }
    for(var y=1u;y<4u;y++){
        for(var x=1u;x<4u;x++){
            let displacement=vertex(p+x*u+y*v)-fan(p,u,v,vec2f(f32(x),f32(y)));
            if length(displacement)*g.pixels>0.5 {return false;}
        }
    }
    var sum=0.;
    for(var j=0u;j<16u;j++){
        let r=vec2u(j%4u,j/4u);
        let cell=p+r.x*u+r.y*v;
        let st=vec2f(r)+f;
        let pair=textureLoad(surface,chart_coord(first,st,g.side,g.width),0).xy;
        let alpha=f32(pair.x>>24u)/255.;
        let ref_pos=(vec3f(cell)+f*vec3f(u+v))*pitch-a*(f32(pair.y&65535u)/65535.*g.span[k]);
        let old=mix(vertex(cell),vertex(cell+u+v),f);
        let candidate=fan(p,u,v,st);
        // Reject large silhouette displacement even for a transparent centre.
        if length(old-candidate)*g.pixels>0.5 {return false;}
        for(var l=0u;l<5u;l++){
            let tangent=select(vec3f(u),vec3f(v),l>2u);
            let eye=select(normalize(a+select(tangent,-tangent,(l&1u)!=0u)),a,l==0u);
            let extra=screen_error(candidate-ref_pos,eye)-screen_error(old-ref_pos,eye);
            sum+=alpha*max(extra,0.)*g.pixels;
        }
    }
    return sum<=g.error*80.;
}

fn emit_page(id:vec3u,reduce:bool){
    if outside(id) || atomicLoad(&control[6])!=0u {return;}
    let page=pages[page_id(id)];
    if page.y==0u {return;}
    let positive=(id.y&1u)!=0u;
    let base=page.x*4u;
    if reduce && page.y==16u && accept(page.x) {
        let start=atomicAdd(&control[0],48u);
        atomicAdd(&control[7],1u);
        for(var j=0u;j<16u;j++){
            tri(start+3u*j,base+corner_id(vec2u(2u)),base+corner_id(ring(j)),base+corner_id(ring(j+1u)),positive);
        }
    }else{
        let start=atomicAdd(&control[0],6u*page.y);
        for(var j=0u;j<page.y;j++){
            let b=base+4u*j;
            tri(start+6u*j,b,b+1u,b+3u,positive);
            tri(start+6u*j+3u,b,b+3u,b+2u,positive);
        }
    }
}
@compute @workgroup_size(64)
fn emit(@builtin(global_invocation_id) id:vec3u){emit_page(id,false);}
@compute @workgroup_size(64)
fn simplify(@builtin(global_invocation_id) id:vec3u){emit_page(id,true);}

@compute @workgroup_size(1)
fn publish(){
    if atomicLoad(&control[6])==0u && atomicLoad(&control[0])!=0u{
        atomicStore(&control[1],1u);
    }
}
