// Keep the reusable four-sample API under link and Naga validation.
// The native deferred pass references only the single-sample entry points.
import voxlets::voxel_view::{packet,local_ray};
import voxlets::voxels::{items,Hit,key,pixel_shift,sample_normal,EMPTY};
import package::tiles::{count_rect,reserve_list,fill_rect};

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

// Exercise the forward renderer's contiguous list helpers in the shader
// link and validation test. Each step is a separate dispatch at runtime.
@compute @workgroup_size(1)
fn check_lists(@builtin(workgroup_id) group:vec3u) {
    let size=vec2u(17u,9u);
    let lo=vec2f(7.,0.);
    let hi=vec2f(size);
    count_rect(lo,hi,hi);
    storageBarrier();
    for (var i=0u; i<6u; i++) {
        reserve_list(vec2u(i%3u,i/3u),size);
    }
    storageBarrier();
    fill_rect(lo,hi,hi,group.x);
}
