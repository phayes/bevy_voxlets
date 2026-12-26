// Trace voxels along the rays of a camera or shadow map.
import lodlets_core::scene::Instance;
import lodlets_core::surface::screen;
import lodlets_core::view::{Previous, View};
import package::voxels::{Events, Hit, Ray, RayBounds, walk};

@group(0) @binding(0) public var<uniform> view:View;
@group(0) @binding(1) public var<uniform> previous:Previous;

// A ray through a pixel, in the coordinates of an object's voxels. Interpolate both across a box to
// get the ray of each pixel. W has the clip-space w of the inverse projection at depths 1 and 0.
public struct Line { start:vec4f, along:vec4f }
// Pass a corner of the box in clip space and the depth where its rays start, at least 1.
public fn line(item:Instance,xy:vec2f,z:f32)->Line {
    let far=view.world*vec4f(xy,0.,1.);
    let near=far+z*view.world[2];
    // With perspective, `far` is a direction, so distant cameras lose no precision.
    let along=far.xyz*near.w-near.xyz*far.w;
    return Line(
        vec4f((item.inv*vec4f(near.xyz/near.w,1.)).xyz,near.w),
        vec4f((item.inv*vec4f(along,0.)).xyz,far.w),
    );
}
public fn full_bounds(item:Instance,stop:f32)->RayBounds {
    return RayBounds(vec3f(0.),vec3f(item.dims)*item.edge,stop);
}
// Rays must start at depth 1. They stop at the depth `stop_z`, or never if it's zero.
public fn trace(item:Instance,line:Line,seed:u32,stop_z:f32,field:u32)->Hit {
    var unused:Events;
    let long=length(line.along.xyz);
    var stop=1e20;
    if stop_z>0. {
        let w=mix(line.along.w,line.start.w,stop_z);
        stop=long*(1.-stop_z)/(w*line.start.w);
    }
    let ray=Ray(line.start.xyz,line.along.xyz/long);
    return walk(item,ray,full_bounds(item,stop),seed,field,false,&unused);
}
public fn motion(item:Instance,hit:Hit,pos:vec4f)->vec2f {
    return screen(view.stable*pos)-screen(previous.stable*vec4f(vec4f(hit.pos,1.)*item.old,1.));
}
