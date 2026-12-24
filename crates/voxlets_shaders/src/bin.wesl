import lodlets_core::scene::Instance;
import package::tiles::{CAP, bucket, insert_rect, order_inline, write_bins};
import lodlets_core::view::View;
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

// The insertion atomics can scramble even a pre-sorted batch. Visit the
// nearest candidates first within each tile. Bevy uses reverse depth.
@compute @workgroup_size(CAP)
fn order_tiles(@builtin(workgroup_id) tile:vec3u, @builtin(local_invocation_index) lane:u32) {
    let k=bucket(tile.xy,vec2u(view.viewport.zw));
    let count=atomicLoad(&write_bins[k]);
    var id=0u;
    var depth=0.;
    if lane<count {
        id=atomicLoad(&write_bins[k+2u+lane]);
        depth=-items[id].nearest;
    }
    order_inline(k,lane,count,id,depth);
}
