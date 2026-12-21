import package::fade::volume_pixel;
import nibe_gpu::bits::rank::mask_rank_u64;
import nibe_gpu::math::integer::wide::U64;
import nibe_gpu::rand::sample::cosine_hemisphere_direction;
import nibe_gpu::transforms::frame::orthonormal_basis;

// Prefixes of Bevy 0.20.1 ViewUniform and PreviousViewData.
struct View {
    clip:mat4x4f, stable:mat4x4f, world:mat4x4f, pose:mat4x4f,
    eye:mat4x4f, projection:mat4x4f, unproject:mat4x4f,
    camera:vec3f, exposure:f32, viewport:vec4f,
}
struct Previous { eye:mat4x4f, clip:mat4x4f, stable:mat4x4f }
struct Instance {
    model:mat4x4f, inv:mat4x4f, old:mat4x4f,
    rect:vec4f, lower:vec3f, edge:f32, dims:vec3u, flags:u32,
    seed:u32, phase:u32, material:vec2u,
}
@group(0) @binding(0) var<uniform> view:View;
@group(0) @binding(1) var<uniform> previous:Previous;
@group(0) @binding(2) var<storage,read> items:array<Instance>;
@group(0) @binding(3) var<storage,read> blocks:array<u32>;

struct Vertex {
    @builtin(position) p:vec4f,
    @location(0) @interpolate(flat) id:u32,
}
@vertex fn bounds(@builtin(vertex_index) i:u32,@builtin(instance_index) id:u32)->Vertex {
    let r=items[id].rect;
    let corner=array<vec2f,6>(vec2f(0.,0.),vec2f(1.,0.),vec2f(0.,1.),vec2f(0.,1.),vec2f(1.,0.),vec2f(1.,1.));
    return Vertex(vec4f(mix(r.xy,r.zw,corner[i]),0.,1.),id);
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
fn trace(item:Instance,pixel:vec2f,seed:u32)->Hit {
    let miss=Hit(vec3f(0.),EMPTY,vec3f(0.));
    let near=world(pixel,1.);
    let o=(item.inv*vec4f(near,1.)).xyz;
    // Unit length in the bake's coordinate system, including nonuniform scale.
    let d=normalize((item.inv*vec4f(world(pixel,0.25)-near,0.)).xyz);
    let origin=o-item.lower;
    let h=item.edge;
    let hi=vec3f(item.dims)*h;
    let parallel=abs(d)<vec3f(1e-8);
    if any(parallel & ((origin<vec3f(0.))|(origin>=hi))){return miss;}
    let inv=1./select(d,vec3f(1.),parallel);
    let a=select(-origin*inv,vec3f(-1e20),parallel);
    let b=select((hi-origin)*inv,vec3f(1e20),parallel);
    let lo=min(a,b);
    let up=max(a,b);
    var entry=max(0.,max(lo.x,max(lo.y,lo.z)));
    let end=min(up.x,min(up.y,up.z));
    if entry>=end {return miss;}
    let dims=vec3i(item.dims);
    var cell=clamp(vec3i(floor((origin+d*entry)/h)),vec3i(0),dims-1);
    let forward=select(vec3i(0),vec3i(1),d>vec3f(0.));
    let step=vec3i(sign(d));
    let blocks_dim=item.dims/4u;
    let payload=3u*blocks_dim.x*blocks_dim.y*blocks_dim.z;
    let stride=5u+(item.flags & 1u);
    var budget=-log(1.-draw(seed));
    for(var j=0;j<dims.x+dims.y+dims.z+3;j++) {
        let c=vec3u(cell);
        let q=c/4u;
        let header=3u*(q.x+blocks_dim.x*(q.y+blocks_dim.y*q.z));
        let mask=vec2u(blocks[header],blocks[header+1u]);
        // Jump across an empty 4³ block in a single step. Use the exact
        // integer exit plane on crossed axes, including simultaneous ties.
        let empty=(mask.x|mask.y)==0u;
        let block_min=vec3i(q*4u);
        let boundary=select(cell+forward,block_min+4*forward,empty);
        let next=select((vec3f(boundary)*h-origin)*inv,vec3f(1e30),parallel);
        let exit=min(end,min(next.x,min(next.y,next.z)));
        let bit=c.x%4u+4u*(c.y%4u)+16u*(c.z%4u);
        let found=mask_rank_u64(U64(mask),bit);
        if found.present && exit>entry {
            let i=payload+stride*(blocks[header+2u]+found.rank);
            var k=bitcast<f32>(blocks[i+4u]);
            if (item.flags & 1u)!=0u {
                let rates=vec3f(unpack2x16float(blocks[i+4u]),unpack2x16float(blocks[i+5u]).x);
                k=length(rates*d);
            }
            let tau=k*(exit-entry);
            if budget<tau {return Hit(o+d*(entry+budget/k),i,d);}
            budget-=tau;
        }
        if exit>=end {break;}
        let crossed=next<=vec3f(exit);
        let along=clamp(vec3i(floor((origin+d*exit)/h)),block_min,block_min+3);
        cell=select(select(cell,along,empty),boundary+forward-1,crossed);
        if any(cell<vec3i(0))||any(cell>=dims){break;}
        entry=max(entry,exit);
    }
    return miss;
}
fn screen(p:vec4f)->vec2f{return p.xy/p.w*vec2f(0.5,-0.5)+0.5;}
fn oct(n:vec3f)->u32{
    let a=n.xy/dot(abs(n),vec3f(1.));
    let b=(1.-abs(a.yx))*select(vec2f(-1.),vec2f(1.),a>=vec2f(0.));
    let v=vec2u(round((select(a,b,n.z<0.)*0.5+0.5)*4095.));
    return v.x|(v.y<<12u);
}
fn normal(hit:Hit,item:Instance,seed:u32)->vec3f {
    let i=hit.offset;
    let a=unpack2x16float(blocks[i+1u]);
    let b=unpack2x16float(blocks[i+2u]);
    let c=unpack2x16float(blocks[i+3u]);
    let l=mat3x3f(vec3f(a,b.x),vec3f(0.,b.y,c.x),vec3f(0.,0.,c.y));
    // Nibe's SGGX visible-normal construction with a pre-factored matrix.
    let basis=orthonormal_basis(normalize((-hit.dir)*l));
    let u=vec2f(draw(seed^0x723de134u),draw(seed^0xe729ab11u));
    let local=l*(basis*cosine_hemisphere_direction(u));
    return normalize((vec4f(local,0.)*item.inv).xyz);
}
fn pixel_key(p:vec2f,seed:u32)->u32 {
    return (u32(p.x)+65537u*u32(p.y))^(seed*0xda3e39cbu);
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
@fragment fn camera(v:Vertex)->Output {
    let item=items[v.id];
    if !owns(item,v.p.xy,item.phase) {discard;}
    let seed=pixel_key(v.p.xy,item.seed)^(item.phase*0x9e3779b9u);
    let hit=trace(item,v.p.xy,seed);
    if hit.offset==EMPTY {discard;}
    let pos=item.model*vec4f(hit.pos,1.);
    let clip=view.clip*pos;
    if clip.z<0. || clip.z>clip.w {discard;}
    let velocity=screen(view.stable*pos)-screen(previous.stable*item.old*vec4f(hit.pos,1.));
    let n=normal(hit,item,seed);
    let base=unpack4x8unorm(blocks[hit.offset]).xyz;
    let g=vec4u(pack4x8unorm(vec4f(pow(base,vec3f(1./2.2)),0.82)),item.material.x,
        item.material.y,oct(n)|(6u<<24u));
    return Output(clip.z/clip.w,g,1u,vec4f(n*0.5+0.5,1.),velocity);
}
@fragment fn shadow(v:Vertex)->@builtin(frag_depth) f32 {
    let item=items[v.id];
    if !owns(item,v.p.xy,0u) {discard;}
    let hit=trace(item,v.p.xy,pixel_key(v.p.xy,item.seed)^0x81798ba7u);
    if hit.offset==EMPTY {discard;}
    let clip=view.clip*item.model*vec4f(hit.pos,1.);
    if clip.z<0. || clip.z>clip.w {discard;}
    return clip.z/clip.w;
}
