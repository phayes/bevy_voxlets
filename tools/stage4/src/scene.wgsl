// Prefixes of Bevy 0.20.1 ViewUniform and PreviousViewData.
struct View {
    clip:mat4x4f, stable:mat4x4f, world:mat4x4f, pose:mat4x4f,
    eye:mat4x4f, projection:mat4x4f, unproject:mat4x4f,
    camera:vec3f, exposure:f32, viewport:vec4f,
}
struct Last { eye:mat4x4f, clip:mat4x4f, stable:mat4x4f }
struct Config {
    size:vec4u,        // xyz cells, mode 0 mesh, 1 continuous, 2 first hit, 3 frozen
    lower:vec4f,       // domain minimum, cell edge
    seeds:vec4u,       // visibility, normals, normal mode, lighting mode
    sun:vec4f,         // direction, back transmission
    motion:vec4f,      // bend now, bend last frame, far fraction, shadow bias
    material:vec4u,    // textured, normal maps, fade seed, directional fit + forced depth
}
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(1) var<uniform> view:View;
@group(0) @binding(2) var<uniform> last:Last;
@group(0) @binding(3) var<storage,read> blocks:array<u32>;
@group(0) @binding(4) var pigment:texture_2d<f32>;
@group(0) @binding(5) var detail:texture_2d<f32>;
@group(0) @binding(6) var snapshot:texture_depth_2d;
@group(0) @binding(7) var shadow:texture_depth_2d;
@group(0) @binding(8) var<uniform> light:View;
const EMPTY=0xffffffffu;
// 23 random bits, so neither endpoint rounds into the sample interval.
fn draw(key: u32) -> f32 {
    let state = key * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (f32(((word >> 22u) ^ word) >> 9u) + 0.5) / 8388608.0;
}

fn lookup(cell: vec3u) -> u32 {
    let extent = cfg.size.xyz / 4u;
    let q = cell / 4u;
    let block = 3u * (q.x + extent.x * (q.y + extent.y * q.z));
    let b = cell % 4u;
    let bit = b.x + 4u * (b.y + 4u * b.z);
    let half_index = bit >> 5u;
    let word = blocks[block + half_index];
    let flag = 1u << (bit & 31u);
    if (word & flag) == 0u { return EMPTY; }
    var rank = countOneBits(word & (flag - 1u));
    if half_index != 0u { rank += countOneBits(blocks[block]); }
    let stride = select(5u+(cfg.material.w&1u), 4u, cfg.size.w == 3u);
    return 3u * extent.x * extent.y * extent.z + stride * (blocks[block+2u] + rank);
}

// Mean of a truncated exponential on a unit interval.
fn centroid(t: f32) -> f32 {
    if t < 0.1 { return 0.5 - t / 12.0 + t*t*t / 720.0; }
    let s = exp(-t);
    return 1.0 / t - s / (1.0 - s);
}

fn screen(p:vec4f)->vec2f {return p.xy/p.w*vec2f(0.5,-0.5)+0.5;}
fn bend(p:vec3f, slope:f32)->vec3f {return p+vec3f(slope*p.y,0.,0.);}
fn unbend_normal(n:vec3f)->vec3f {return normalize(n-vec3f(0.,cfg.motion.x*n.x,0.));}
fn velocity(pos:vec3f)->vec2f {
    let old=bend(pos,cfg.motion.y-cfg.motion.x);
    return screen(view.stable*vec4f(pos,1.))-screen(last.stable*vec4f(old,1.));
}
fn key(pixel:vec2f)->u32 {return u32(pixel.x)+65537u*u32(pixel.y);}
fn use_far(pixel:vec2f)->bool {return draw(key(pixel) ^ (cfg.material.z*0xda3e39cbu) ^ 0x549c01fdu)<cfg.motion.z;}
fn light_factor(p:vec3f)->f32 {
    if cfg.seeds.w==0u {return 1.;}
    if cfg.seeds.w==3u {
        // Isolate continuous self transmission at the same shading position
        // and bias. The ordinary shadow map still serves other receivers.
        let l=Ray(p+cfg.motion.w*cfg.sun.xyz,cfg.sun.xyz);
        return 1.-trace(l,1e5,0u,false,true).mass;
    }
    let c=light.clip*vec4f(p+cfg.motion.w*cfg.sun.xyz,1.);
    let uv=screen(c);
    if any(uv<vec2f(0.))||any(uv>=vec2f(1.)){return 1.;}
    let z=textureLoad(shadow,vec2i(uv*vec2f(textureDimensions(shadow))),0);
    return select(0.,1.,c.z/c.w>=z);
}
fn face(n:vec3f,eye:vec3f)->vec3f {return select(-n,n,dot(n,eye)>=0.);}
fn response(n:vec3f)->f32 {
    let s=dot(cfg.sun.xyz,n);
    return max(0.,s)+cfg.sun.w*max(0.,-s);
}
fn visible_normal(i:u32,wo:vec3f,seed:u32)->vec3f {
    if cfg.seeds.z==0u {return face(normalize(vec3f(0.12,0.6,1.)),wo);}
    let a=unpack2x16float(blocks[i+1u]);
    let b=unpack2x16float(blocks[i+2u]);
    let c=unpack2x16float(blocks[i+3u]);
    let L=mat3x3f(vec3f(a,b.x),vec3f(0.,b.y,c.x),vec3f(0.,0.,c.y));
    // SGGX visible distribution. Draw a cosine direction in the transformed
    // hemisphere, then push forward by the Cholesky factor.
    let v=normalize(transpose(L)*bend(wo,-cfg.motion.x));
    let t=normalize(cross(v,select(vec3f(1.,0.,0.),vec3f(0.,1.,0.),abs(v.x)>0.9)));
    let r=draw(seed);
    let phi=6.2831853*draw(seed^0x723de134u);
    let s=v*sqrt(1.-r)+sqrt(r)*(cos(phi)*t+sin(phi)*cross(v,t));
    return unbend_normal(L*s);
}
struct Ray {o:vec3f,d:vec3f}
fn world(pixel:vec2f,z:f32)->vec3f {
    let xy=((pixel-view.viewport.xy)/view.viewport.zw-0.5)*vec2f(2.,-2.);
    let q=view.world*vec4f(xy,z,1.);
    return q.xyz/q.w;
}
fn ray(pixel:vec2f)->Ray {
    let o=world(pixel,1.);
    return Ray(o,normalize(world(pixel,0.25)-o));
}
struct Hit {mass:f32,t:f32,n:vec3f,albedo:vec3f,diffuse:vec3f}
fn trace(r:Ray,far:f32,id:u32,casting:bool,transmission:bool)->Hit {
    var result:Hit;
    let d=bend(r.d,-cfg.motion.x);
    let origin=bend(r.o,-cfg.motion.x)-cfg.lower.xyz;
    let h=cfg.lower.w;
    let dims=cfg.size.xyz;
    let hi=vec3f(dims)*h;
    let parallel=abs(d)<vec3f(1e-8);
    if any(parallel & ((origin<vec3f(0.))|(origin>=hi))){return result;}
    let inv=1./select(d,vec3f(1.),parallel);
    let a=select(-origin*inv,vec3f(-1e20),parallel);
    let b=select((hi-origin)*inv,vec3f(1e20),parallel);
    let lo=min(a,b);
    let up=max(a,b);
    var entry=max(0.,max(lo.x,max(lo.y,lo.z)));
    let end=min(far,min(up.x,min(up.y,up.z)));
    if entry>=end {return result;}
    var cell=clamp(vec3i(floor((origin+d*entry)/h)),vec3i(0),vec3i(dims)-1);
    let forward=select(vec3i(0),vec3i(1),d>vec3f(0.));
    let step=vec3i(sign(d));
    let integrate=transmission || (cfg.size.w==1u && !casting);
    let fixed=cfg.size.w==3u;
    let seed=id^(cfg.seeds.x*0x9e3779b9u)^select(0u,0x81798ba7u,casting);
    var budget=-log(1.-draw(seed));
    for(var j=0u;j<dims.x+dims.y+dims.z+3u;j++){
        let next=select((vec3f(cell+forward)*h-origin)*inv,vec3f(1e30),parallel);
        let exit=min(end,min(next.x,min(next.y,next.z)));
        let i=lookup(vec3u(cell));
        if i!=EMPTY && exit>entry {
            var k=1.;
            if !fixed {
                if (cfg.material.w&1u)==1u {
                    let rates=vec3f(unpack2x16float(blocks[i+4u]),unpack2x16float(blocks[i+5u]).x);
                    k=length(rates*d);
                }else{k=bitcast<f32>(blocks[i+4u]);}
            }
            let tau=k*(exit-entry);
            if transmission {
                result.mass+=(1.-result.mass)*(1.-exp(-tau));
                if result.mass>0.99999 {break;}
            }else if fixed || integrate || budget<tau {
                var t=entry;
                var w=1.;
                if integrate {
                    w=(1.-result.mass)*(1.-exp(-tau));
                    t+=(exit-entry)*centroid(tau);
                } else if !fixed {t+=budget/k;}
                result.mass+=w;
                result.t+=w*t;
                if casting {return result;}
                let base=unpack4x8unorm(blocks[i]).xyz;
                let s=(cfg.seeds.y*0x5c4cb425u)^id^(i*0x243f6a89u)^0xf18c036bu;
                let n=visible_normal(i,-r.d,s);
                var f=response(n);
                if integrate && cfg.seeds.z==2u {
                    for(var l=1u;l<4u;l++){f+=response(visible_normal(i,-r.d,s^(l*0x6b49d8c5u)));}
                    f*=0.25;
                }
                result.diffuse+=w*base*f;
                result.albedo+=w*base;
                result.n=n;
                if !integrate || result.mass>0.99999 {break;}
            }else{budget-=tau;}
        }
        if exit>=end{break;}
        cell+=select(vec3i(0),step,next<=vec3f(exit));
        if any(cell<vec3i(0))||any(cell>=vec3i(dims)){break;}
        entry=max(entry,exit);
    }
    if result.mass>0.{result.t/=result.mass;}
    return result;
}

@vertex fn triangle(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
    return vec4f(vec2f(f32((i<<1u)&2u),f32(i&2u))*2.-1.,0.,1.);
}
struct Vertex {
    @builtin(position) p:vec4f, @location(0) pos:vec3f, @location(1) uv:vec2f,
    @location(2) normal:vec3f, @location(3) tangent:vec4f,
}
@vertex fn mesh(@location(0) p:vec3f,@location(1) uv:vec2f,@location(2) n:vec3f,@location(3) t:vec4f,
    @location(4) a:vec4f,@location(5) b:vec4f,@location(6) c:vec4f,@location(7) d:vec4f)->Vertex {
    let pos=bend((mat4x4f(a,b,c,d)*vec4f(p,1.)).xyz,cfg.motion.x);
    return Vertex(view.clip*vec4f(pos,1.),pos,uv,n,t);
}
fn ink(uv:vec2f)->vec4f {
    if cfg.material.x==0u {return vec4f(0.105,0.32,0.045,1.);}
    let dims=vec2i(textureDimensions(pigment));
    return textureLoad(pigment,clamp(vec2i(uv*vec2f(dims)),vec2i(0),dims-1),0);
}
fn oct(n:vec3f)->u32{
    let a=n.xy/dot(abs(n),vec3f(1.));
    let b=(1.-abs(a.yx))*select(vec2f(-1.),vec2f(1.),a>=vec2f(0.));
    let v=vec2u(round((select(a,b,n.z<0.)*0.5+0.5)*4095.));
    return v.x|(v.y<<12u);
}
fn rgb9e5(rgb:vec3f)->u32{
    let maxc=max(max(rgb.x,rgb.y),max(rgb.z,1.e-6));
    let e=clamp(ceil(log2(maxc/511.))+24.,0.,31.);
    let u=vec3u(round(rgb*exp2(24.-e)));
    return u.x|(u.y<<9u)|(u.z<<18u)|(u32(e)<<27u);
}
struct Output {
    @builtin(frag_depth) z:f32,
    @location(0) g:vec4u, @location(1) route:u32, @location(2) normal:vec4f,
    @location(3) motion:vec2f, @location(4) diagnostics:vec4f,
}
fn surface(pos:vec3f,z:f32,n:vec3f,base:vec3f)->Output {
    var g=vec4u(pack4x8unorm(vec4f(pow(base,vec3f(1./2.2)),0.82)),0u,pack4x8unorm(vec4f(0.3,0.,1.,0.)),oct(n)|(4u<<24u));
    if cfg.seeds.w!=2u {
        g.y=rgb9e5(base*(0.16+response(n)*light_factor(pos)));
        g.w=oct(n)|(1u<<24u);
    }
    let v=velocity(pos);
    return Output(z,g,1u,vec4f(n*0.5+0.5,1.),v,vec4f(1.,distance(pos,view.camera),v));
}
@fragment fn near(v:Vertex)->Output {
    let dp=cross(dpdx(v.pos),dpdy(v.pos));
    let base=ink(v.uv);
    if base.a<0.5 || ((cfg.material.w&2u)==0u && use_far(v.p.xy)){discard;}
    var n=normalize(dp);
    if cfg.material.x!=0u && cfg.material.y!=0u {
        n=normalize(v.normal);
        if cfg.material.y==2u {
            let size=vec2i(textureDimensions(detail));
            let m=textureLoad(detail,clamp(vec2i(v.uv*vec2f(size)),vec2i(0),size-1),0).xyz*2.-1.;
            let t=normalize(v.tangent.xyz-n*dot(n,v.tangent.xyz));
            n=normalize(t*m.x+cross(n,t)*sign(v.tangent.w)*m.y+n*m.z);
        }
        n=unbend_normal(n);
    }
    return surface(v.pos,v.p.z,face(n,view.camera-v.pos),base.rgb);
}
@fragment fn opaque(@builtin(position) p:vec4f)->Output {
    if !use_far(p.xy){discard;}
    let r=ray(p.xy);
    let hit=trace(r,1e5,key(p.xy),false,false);
    if hit.mass==0.{discard;}
    let pos=r.o+hit.t*r.d;
    let clip=view.clip*vec4f(pos,1.);
    return surface(pos,clip.z/clip.w,hit.n,hit.albedo);
}
@fragment fn cast_mesh(v:Vertex){
    if ink(v.uv).a<0.5 || ((cfg.material.w&2u)==0u && use_far(v.p.xy)){discard;}
}
@fragment fn cast_volume(@builtin(position) p:vec4f)->@builtin(frag_depth) f32 {
    if !use_far(p.xy){discard;}
    let r=ray(p.xy);
    let h=trace(r,1e5,key(p.xy),true,false);
    if h.mass==0.{discard;}
    let clip=view.clip*vec4f(r.o+h.t*r.d,1.);
    return clip.z/clip.w;
}
struct Composite { @location(0) color:vec4f, @location(1) diagnostics:vec4f }
@fragment fn composite(@builtin(position) p:vec4f)->Composite {
    if !use_far(p.xy){discard;}
    let r=ray(p.xy);
    let z=textureLoad(snapshot,vec2i(p.xy),0);
    var far=1e5;
    if z>0.{far=distance(world(p.xy,z),r.o);}
    let hit=trace(r,far,key(p.xy),false,false);
    if hit.mass<=0.{discard;}
    let pos=r.o+hit.t*r.d;
    let color=0.16*hit.albedo+light_factor(pos)*hit.diffuse;
    return Composite(vec4f(color,hit.mass),vec4f(hit.mass,distance(pos,view.camera),velocity(pos)));
}
