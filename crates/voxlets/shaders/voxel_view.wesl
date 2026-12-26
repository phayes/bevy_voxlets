// Trace voxels along the rays of a camera or shadow map.
import lodlets_core::scene::Instance;
import lodlets_core::surface::screen;
import lodlets_core::view::{Previous, View};
import package::voxels::{Events, Hit, Ray, RayBounds, walk};

@group(0) @binding(0) public var<uniform> view:View;
@group(0) @binding(1) public var<uniform> previous:Previous;

// Ray endpoints in the object's voxel coordinates, before division by w. `near` is the start and
// `far` is at depth 0, with w = 0 for a point at infinity. Interpolate both endpoints across the
// box to get the ray through each pixel.
public struct Line { near:vec4f, far:vec4f }
// Pass the corner's clip-space coordinates and a starting depth `z` of at least 1.
public fn line(item:Instance,xy:vec2f,z:f32)->Line {
    let far=view.world*vec4f(xy,0.,1.);
    return Line(item.inv*(far+z*view.world[2]),item.inv*far);
}
public fn full_bounds(item:Instance,stop:f32)->RayBounds {
    return RayBounds(vec3f(0.),vec3f(item.dims)*item.edge,stop);
}
// Use a ray starting at depth 1 when stopping at `stop_z`. Pass 0 to trace through the whole box,
// including for shadow rays that start beyond depth 1.
public fn trace(item:Instance,line:Line,seed:u32,stop_z:f32,field:u32)->Hit {
    var unused:Events;
    let near=line.near;
    let far=line.far;
    let along=far.xyz*near.w-near.xyz*far.w;
    let long=length(along);
    var stop=1e20;
    if stop_z>0. { stop=long*(1.-stop_z)/(mix(far.w,near.w,stop_z)*near.w); }
    let ray=Ray(near.xyz/near.w,along/long);
    return walk(item,ray,full_bounds(item,stop),seed,field,false,&unused);
}
public fn motion(item:Instance,hit:Hit,pos:vec4f)->vec2f {
    return screen(view.stable*pos)-screen(previous.stable*vec4f(vec4f(hit.pos,1.)*item.old,1.));
}
