// Write item indices in key order. Run the steps in the order given by Nibe's `SortPlan`.
import nibe_gpu::device::sort::{SortStep, radix_sort_indices};
import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};

@group(0) @binding(0) var<uniform> step: SortStep;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read_write> order: array<u32>;
@group(0) @binding(3) var<storage, read_write> workspace: array<u32>;

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(ctx: WorkgroupContext, @builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u) {
    radix_sort_indices(step, &keys, &order, &workspace, group, groups, ctx);
}
