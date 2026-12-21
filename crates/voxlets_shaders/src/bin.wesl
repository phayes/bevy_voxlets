import package::scene::{View, Instance};
import package::tiles::insert_rect;
@group(0) @binding(0) var<uniform> view:View;
@group(0) @binding(2) var<storage,read> items:array<Instance>;

@compute @workgroup_size(64)
fn bin_instances(@builtin(global_invocation_id) tid:vec3u) {
    if tid.x >= arrayLength(&items) {return;}
    let r = items[tid.x].rect;
    let size = view.viewport.zw;
    let lo = vec2f(1.+r.x,1.-r.w) * 0.5 * size;
    let hi = vec2f(1.+r.z,1.-r.y) * 0.5 * size;
    insert_rect(lo,hi,size,tid.x);
}
