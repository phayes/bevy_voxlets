// Drawing needs only the far mesh, its material texture and uniforms.
// The source voxels and temporary bake buffers can be released after baking.
import package::proxy_common::{Grid,axis,index_of,chart_coord,fitted_alpha,tangents,lattice,patch_uv};
import package::proxy_sampling::{params,eye_ray,sample_seed,threshold};
import package::proxy_sampling::visible_normal;
import lodlets_core::fade::volume_pixel;

@group(0) @binding(1) var<uniform> g:Grid;
@group(0) @binding(2) var<storage,read> points:array<vec4f>;
@group(0) @binding(3) var<storage,read> quads:array<vec4u>;
@group(0) @binding(4) var image:texture_2d<u32>;

struct Vertex {
    @builtin(position) pos:vec4f,
    @location(0) @interpolate(perspective,sample) uv:vec2f,
    @location(1) @interpolate(flat) page:vec2u,
    @location(2) @interpolate(flat) salt:u32,
}

@vertex fn net_vertex(@builtin(vertex_index) id:u32)->Vertex{
    let face=id/4u;
    let q=quads[face];
    let k=(q.w>>1u)&3u;
    let uv=tangents(k);
    let st=vec2u(id&1u,(id>>1u)&1u);
    let pos=lattice(q)+st.x*axis(uv.x)+st.y*axis(uv.y);
    let point=points[index_of(pos,g.dims+1u)];
    let full=(q.w&8u)!=0u;
    let offset=select(vec2u(),patch_uv(q.xyz,k),full);
    let base=face-offset.x-4u*offset.y;
    let seed=g.seed+index_of(quads[base].xyz,g.dims)*31337u+(q.w&7u)*61u;
    return Vertex(params.clip_from_field*(g.world*point),vec2f(offset+st),vec2u(base,select(1u,4u,full)),seed);
}
@fragment fn display(in:Vertex,@builtin(front_facing) front:bool,@builtin(sample_index) lane:u32)->@location(0) vec4f{
    // Draw only the nearer face because its coverage already includes the whole interval.
    // Account for reflections in both the model transform and the projection.
    if front!=((params.sampling.z==0u)==(g.reserved.x>0.)) {discard;}
    let px=floor(in.pos.xy)+0.5;
    if !volume_pixel(px,g.fade,params.sampling.x){discard;}
    let st=clamp(in.uv,vec2f(),vec2f(f32(in.page.y)-0.000001));
    let coord=chart_coord(in.page.x,st,g.side,g.width);
    let salt=in.salt+u32(st.x)+65537u*u32(st.y);
    let pair=textureLoad(image,coord,0);
    let seed=sample_seed(px,salt);
    let toward_eye=(g.local*vec4f(-eye_ray(px).direction,0.)).xyz;
    let coverage=fitted_alpha(pair,toward_eye,g.reserved.y!=0.);
    if threshold(seed,lane)>=coverage {discard;}
    let n=visible_normal(pair.y>>16u,toward_eye,seed,lane);
    let sun=(g.local*vec4f(params.sun.xyz,0.)).xyz;
    let light=mix(max(dot(n,sun),0.),1.,params.sun.w);
    return vec4f(unpack4x8unorm(pair.x).xyz*light,1.);
}
