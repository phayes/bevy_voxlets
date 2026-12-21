// Keep the reusable four-sample API under link and Naga validation.
// The native deferred pass references only the single-sample entry points.
import package::render::{items,packet,local_ray,Hit,key,pixel_shift,sample_normal,EMPTY};

@group(0) @binding(13) var<storage,read_write> normals:array<vec4f>;
@compute @workgroup_size(1)
fn check_samples(@builtin(global_invocation_id) id:vec3u) {
    let item=items[id.x];
    let pixel=vec2f(id.xy)+0.5;
    let seed=key(pixel,pixel_shift(vec2f(0.)),item.seed);
    let events=packet(id.x,item,pixel,seed,0.,0u);
    let ray=local_ray(item,pixel);
    for (var i=0u;i<4u;i++) {
        if events.offsets[i]==EMPTY {continue;}
        let hit=Hit(ray.o+ray.d*events.distances[i],events.offsets[i],ray.d);
        normals[id.x*4u+i]=vec4f(sample_normal(hit,item,seed,0u,i),events.distances[i]);
    }
}
