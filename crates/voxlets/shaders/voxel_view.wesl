// Trace voxels along the rays of a camera or shadow map.
import lodlets_core::scene::Instance;
import lodlets_core::surface::screen;
import lodlets_core::view::{Previous, View};
import package::voxels::{Events, Hit, Ray, RayBounds, walk};

@group(0) @binding(0) public var<uniform> view:View;
@group(0) @binding(1) public var<uniform> previous:Previous;

// A ray through a pixel, in the coordinates of an object's voxels. Interpolate both across a box to
// get the ray of each pixel. They are the points where the ray starts and where it reaches depth 0,
// before the division by w, which is zero for a point at infinity.
public struct Line { near:vec4f, far:vec4f }
// Pass a corner of the box in clip space and the depth where its rays start, at least 1.
public fn line(item:Instance,xy:vec2f,z:f32)->Line {
    let far=view.world*vec4f(xy,0.,1.);
    return Line(item.inv*(far+z*view.world[2]),item.inv*far);
}
public fn full_bounds(item:Instance,stop:f32)->RayBounds {
    return RayBounds(vec3f(0.),vec3f(item.dims)*item.edge,stop);
}
// Rays must start at depth 1. They stop at the depth `stop_z`, or never if it's zero.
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
