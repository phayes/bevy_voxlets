// A workgroup traces stratified rays through one candidate cell. BVH links
// are relative to each mesh root, so placements share their triangle data.
import nibe_gpu::spatial::bvh::{BvhNode, bvh_view, bvh_ray, bvh_ray_step};
import nibe_gpu::geom::triangle::triangle_ray_intersection;

struct Params {
    lower: vec3f, edge: f32,
    dims: vec3u, root: u32,
    count: u32, samples: u32, seed: u32, directional: u32,
}
struct Instance { inv: mat4x4f, base: u32, count: u32, flip: u32, force_scalar: u32 }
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

fn load(m:Surface,p:vec2i)->Texel {
    let q=vec2u(clamp(p,vec2i(0),vec2i(i32(m.width)-1,i32(m.height)-1)));
    return texels[m.base+q.y*m.width+q.x];
}
fn blend(a:Texel,b:Texel,t:f32)->Texel {
    return Texel(mix(a.rgba,b.rgba,t),mix(a.normal,b.normal,t),0.);
}
fn texel(m:Surface,uv:vec2f)->Texel {
    let st=clamp(uv,vec2f(0.),vec2f(1.))*vec2f(f32(m.width),f32(m.height));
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
fn trace(o:vec3f,d:vec3f,reversed:bool)->Hit {
    var result:Hit;
    var depth=cfg.edge;
    var winner=vec2u(0xffffffffu);
    var scene=bvh_ray(bvh_view(cfg.root,cfg.count),o,d,0.,depth);
    while !scene.cursor.done {
        if !bvh_ray_step(&scene,nodes[scene.cursor.index]) {continue;}
        let item=instances[scene.id];
        let origin=(item.inv*vec4f(o,1.)).xyz;
        let dir=(item.inv*vec4f(d,0.)).xyz;
        var mesh=bvh_ray(bvh_view(item.base,item.count),origin,dir,0.,depth);
        while !mesh.cursor.done {
            if !bvh_ray_step(&mesh,nodes[mesh.cursor.index]) {continue;}
            let face=faces[mesh.id];
            let a=vertices[face.x];
            let b=vertices[face.y];
            let c=vertices[face.z];
            let hit=triangle_ray_intersection(a.p,b.p,c.p,origin,dir,0.,depth);
            if !hit.hit || hit.t==select(cfg.edge,0.,reversed) {continue;}
            if hit.t==depth && (scene.id>winner.x || (scene.id==winner.x && mesh.id>=winner.y)) {continue;}
            let m=surfaces[face.w];
            if (m.flags&1u)==0u && hit.front==(item.flip!=0u) {continue;}
            let w=hit.weights;
            let v_n=a.v_n*w.x+b.v_n*w.y+c.v_n*w.z;
            let sample=texel(m,vec2f(dot(vec3f(a.u,b.u,c.u),w),v_n.x));
            // A rejected texel must not shorten the intersection interval.
            if sample.rgba.a<m.cutoff {continue;}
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
            result=Hit(sample.rgba.xyz,1./dot(abs(g),vec3f(1.)),normalize(n*inv),1u-item.force_scalar);
            winner=vec2u(scene.id,mesh.id);
            depth=hit.t;
        }
    }
    return result;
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
    result.ab=pack2x16float(vec2f(a,b));
    result.ce=pack2x16float(vec2f(c,e));
    result.fg=pack2x16float(vec2f(f,g));
    if cfg.directional!=0u {
        var rates:vec3f;
        if s.directional!=0u {
            rates=vec3f(rate(s.hits.x,trials),rate(s.hits.y,trials),rate(s.hits.z,trials));
        } else {
            rates=vec3f(rate(s.hits.x+s.hits.y+s.hits.z,trials*3u));
        }
        result.k=pack2x16float(rates.xy);
        result.z=pack2x16float(vec2f(rates.z,0.));
    } else {
        result.k=bitcast<u32>(rate(s.hits.x+s.hits.y+s.hits.z,trials*3u));
    }
    return result;
}
@compute @workgroup_size(64)
fn bake(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=active_cells[group.x];
    let b=id/64u;
    let dims=cfg.dims/4u;
    let block=vec3u(b%dims.x,b/dims.x%dims.y,b/dims.x/dims.y);
    let coords=block*4u+vec3u(id%4u,id/4u%4u,id/16u%4u);
    let lower=cfg.lower+vec3f(coords)*cfg.edge;
    let trials=cfg.samples*cfg.samples;
    var sum:Accum;
    for(var i=lane;i<3u*trials;i+=64u) {
        let key=cfg.seed^(id*0x9e3779b9u)^(i*0x85ebca6bu);
        let axis=i/trials;
        let reversed=(i%trials)%2u!=0u;
        var p=vec3f(0.);
        var d=vec3f(0.);
        d[axis]=select(1.,-1.,reversed);
        p[axis]=select(0.,1.,reversed);
        p[(axis+1u)%3u]=(f32(i%cfg.samples)+jitter(key))/f32(cfg.samples);
        p[(axis+2u)%3u]=(f32(i%trials/cfg.samples)+jitter(key^0x71ad81d1u))/f32(cfg.samples);
        let hit=trace(lower+p*cfg.edge,d,reversed);
        if hit.weight>0. {
            sum.hits[axis]+=1u;
            sum.directional|=hit.directional;
            sum.weight+=hit.weight;
            sum.color+=hit.color*hit.weight;
            let n=hit.normal;
            sum.diag+=n*n*hit.weight;
            sum.off+=n.xxy*n.yzz*hit.weight;
        }
    }
    sums[lane]=sum;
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
    if lane==0u { cells[group.x]=encode(sums[0],trials); }
}
