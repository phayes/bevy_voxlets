// Split samples between meshlets and voxels. Run `decide` once per camera before choosing
// voxel detail for the camera and its shadow maps. Most maps use the camera's split. For coarse
// maps, the CPU can assign all samples of a stationary part to voxels.
import lodlets::handoff::voxel_share;
import lodlets::scene::Row;
import package::levels::{Part, ROW, THREADS, eye, levels, objects, parts, pixel_scale, sights, state};

// The CPU left this part's voxel share for `decide` to calculate.
const UNDECIDED: u32 = 0xffffffffu;

fn share(object: Row, part: Part) -> u32 {
    // Match `Object::sizes` in `handoff.rs`. Measure the finest voxel at the nearest point
    // of the occupied box. Use distance so turning the camera does not change the split.
    let finest = levels[part.first_level];
    var apart = 1.;
    if eye.origin.w != 0. {
        let inside = (object.inverse * vec4f(eye.origin.xyz, 1.)).xyz;
        let nearest = clamp(inside, finest.low, finest.high);
        apart = length((object.world * vec4f(nearest - inside, 0.)).xyz);
    }
    let size = finest.edge * pixel_scale(eye.clip_from_world * object.world, apart);
    return voxel_share(size, part.switch_size * eye.voxel_switch);
}

// Fill in only the shares the CPU left undecided. Use one workgroup for every THREADS objects.
@compute @workgroup_size(THREADS)
fn decide(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = (id.y * ROW + id.x) * THREADS + thread;
    if i >= eye.count { return; }
    let sight = sights[eye.first + i];
    let object = objects[sight.object];
    for (var p = 0u; p < sight.parts; p++) {
        let row = sight.first_share + p;
        if state[row] == UNDECIDED { state[row] = share(object, parts[sight.first_part + p]); }
    }
}
