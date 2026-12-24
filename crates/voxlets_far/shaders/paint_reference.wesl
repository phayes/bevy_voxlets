// Draw the original voxels under the same light as the far mesh for comparison.
import package::proxy_sampling::{params,eye_ray,sample_seed};
import package::voxels::{items,Ray,RayBounds,packet_ray,sample_normal,Hit,word,EMPTY};
@id(5) override SUBPIXEL:bool=false;
struct Out {
    @builtin(position) pos:vec4f,
    @location(0) @interpolate(flat) id:u32,
    @location(1) @interpolate(linear,sample) screen:vec2f,
}
@vertex fn card(@builtin(vertex_index) i:u32,@builtin(instance_index) id:u32)->Out {
    let corners=array<vec2f,6>(vec2f(),vec2f(1.,0.),vec2f(1.),vec2f(),vec2f(1.),vec2f(0.,1.));
    let item=items[id];
    let c=item.lower+0.5*item.edge*vec3f(item.dims);
    let m=params.clip_from_field*item.model;
    let h=0.5*item.edge*vec3f(item.dims);
    let r=abs(m[0].xy)*h.x+abs(m[1].xy)*h.y+abs(m[2].xy)*h.z;
    let xy=(m*vec4f(c,1.)).xy+(2.*corners[i]-1.)*(r+2./params.viewport.zw);
    return Out(vec4f(xy,0.5,1.),id,xy);
}
struct Pixel { @builtin(frag_depth) depth:f32, @location(0) rgba:vec4f }
@fragment fn direct(in:Out,@builtin(sample_index) lane:u32)->Pixel {
    let item=items[in.id];
    let px=floor(in.pos.xy)+0.5;
    let eye=eye_ray(select(px,(in.screen*vec2f(0.5,-0.5)+0.5)*params.viewport.zw,SUBPIXEL || params.viewport.z<200.));
    let d=(item.inv*vec4f(eye.direction,0.)).xyz;
    let ray=Ray((item.inv*vec4f(eye.start,1.)).xyz,normalize(d));
    let bound=RayBounds(vec3f(),item.edge*vec3f(item.dims),eye.stop*length(d));
    let seed=sample_seed(px,item.seed);
    let h=packet_ray(in.id,item,ray,bound,seed,item.material.x);
    let offset=h.offsets[lane];
    if offset==EMPTY {discard;}
    let hit=Hit(ray.o+h.distances[lane]*ray.d,offset,ray.d);
    let n=sample_normal(hit,item,seed,0u,lane);
    let light=mix(max(dot(n,params.sun.xyz),0.),1.,params.sun.w);
    let p=params.clip_from_field*item.model*vec4f(hit.pos,1.);
    return Pixel(p.z/p.w,vec4f(unpack4x8unorm(word(offset)).xyz*light,1.));
}
