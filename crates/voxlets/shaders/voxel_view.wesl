// Trace voxels along the rays of a camera or shadow map.
import lodlets_core::scene::Instance;
import lodlets_core::surface::screen;
import lodlets_core::view::{Previous, View};
import package::voxels::{Events, Hit, Ray, RayBounds, packet_ray, walk};

@group(0) @binding(0) public var<uniform> view:View;
@group(0) @binding(1) public var<uniform> previous:Previous;

public fn world(pixel:vec2f,z:f32)->vec3f {
    let xy=((pixel-view.viewport.xy)/view.viewport.zw-0.5)*vec2f(2.,-2.);
    let q=view.world*vec4f(xy,z,1.);
    return q.xyz/q.w;
}
public fn local_ray(item:Instance,pixel:vec2f)->Ray {
    let near=world(pixel,1.);
    let o=(item.inv*vec4f(near,1.)).xyz;
    // Unit length in the bake's coordinate system, including nonuniform scale.
    let d=normalize((item.inv*vec4f(world(pixel,0.25)-near,0.)).xyz);
    return Ray(o,d);
}
public fn full_bounds(item:Instance,pixel:vec2f,ray:Ray,stop_z:f32)->RayBounds {
    var dist=1e20;
    if stop_z>0. {
        let stop=(item.inv*vec4f(world(pixel,stop_z),1.)).xyz;
        dist=dot(stop-ray.o,ray.d);
    }
    return RayBounds(vec3f(0.),vec3f(item.dims)*item.edge,dist);
}
public fn trace(instance:u32,item:Instance,pixel:vec2f,seed:u32,stop_z:f32,field:u32)->Hit {
    var unused:Events;
    let ray=local_ray(item,pixel);
    return walk(instance,item,ray,full_bounds(item,pixel,ray,stop_z),seed,field,false,&unused);
}
// Four stratified optical samples along a common centre ray. For per-lane
// depth tests pass the farthest reverse-Z limit, then test each hit.
public fn packet(instance:u32,item:Instance,pixel:vec2f,seed:u32,stop_z:f32,field:u32)->Events {
    let ray=local_ray(item,pixel);
    return packet_ray(instance,item,ray,full_bounds(item,pixel,ray,stop_z),seed,field);
}
public fn motion(item:Instance,hit:Hit,pos:vec4f)->vec2f {
    return screen(view.stable*pos)-screen(previous.stable*vec4f(vec4f(hit.pos,1.)*item.old,1.));
}
