// Draw the far mesh in Bevy's deferred prepass. Each face has its own texture patch.
// The mesh and individual voxels share the tile mask and opaque depth buffer.
import package::proxy_common::{Grid,axis,index_of,tangents,lattice,chart_coord,fitted_alpha};
import package::bevy::oct;
import lodlets_core::surface::screen;
import voxlets::voxel_view::{view,previous,world};
import voxlets::voxels::{key,draw};
import package::proxy_sampling::visible_normal;
import lodlets_core::fade::volume_pixel;

// In order, the voxel tag, sampling phase and two G-buffer words shared by all surfaces.
@group(0) @binding(2) var<uniform> mask:vec4u;
@group(1) @binding(0) var<uniform> g:Grid;
@group(1) @binding(1) var<storage,read> points:array<vec4f>;
@group(1) @binding(2) var<storage,read> quads:array<vec4u>;
@group(1) @binding(3) var image:texture_2d<u32>;

struct Vertex {
    @builtin(position) pos:vec4f,
    @location(0) world:vec3f,
    @location(1) uv:vec2f,
    @location(2) @interpolate(flat) page:u32,
    @location(3) @interpolate(flat) salt:u32,
}

@vertex fn net_vertex(@builtin(vertex_index) id:u32)->Vertex{
    let face=id/4u;
    let q=quads[face];
    let uv=tangents((q.w>>1u)&3u);
    let st=vec2u(id&1u,(id>>1u)&1u);
    let p=lattice(q)+st.x*axis(uv.x)+st.y*axis(uv.y);
    let pos=g.world*points[index_of(p,g.dims+1u)];
    let salt=g.seed+index_of(q.xyz,g.dims)*31337u+(q.w&7u)*61u;
    return Vertex(view.clip*pos,pos.xyz,vec2f(st),face,salt);
}

struct Surface {
    @location(0) gbuffer:vec4u, @location(1) route:u32,
    @location(2) normal:vec4f, @location(3) motion:vec2f,
}
@fragment fn display(in:Vertex,@builtin(front_facing) front:bool)->Surface {
    if (front!=(g.reserved.x>0.)){discard;}
    let px=floor(in.pos.xy)+0.5;
    if volume_pixel(px,mask.x,mask.y){discard;}
    let coord=chart_coord(in.page,clamp(in.uv,vec2f(),vec2f(0.999999)),g.side,g.width);
    let pair=textureLoad(image,coord,0);
    // Use two depths at this pixel. Orthographic rays are parallel and have different origins.
    let eye=(g.local*vec4f(normalize(world(px,1.)-world(px,0.25)),0.)).xyz;
    let seed=key(px,0u,in.salt)^(mask.y*0x9e3779b9u);
    if draw(seed)>=fitted_alpha(pair,eye,true){discard;}
    let n=(g.world*vec4f(visible_normal(pair.y>>16u,eye,seed,0u),0.)).xyz;
    let base=unpack4x8unorm(pair.x).xyz;
    let gb=vec4u(pack4x8unorm(vec4f(pow(base,vec3f(1./2.2)),0.82)),mask.z,mask.w,oct(n)|(6u<<24u));
    let place=vec4f(in.world,1.);
    let motion=screen(view.stable*place)-screen(previous.stable*place);
    return Surface(gb,1u,vec4f(n*0.5+0.5,1.),motion);
}
