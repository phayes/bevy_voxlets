// Gives every object of a crowd its own row in `sights`. Run `spread` before anything in `levels`.
import package::levels::{ROW, Sight, THREADS};

// At most 64 objects of a crowd in one view.
struct Spread {
    // The row of the first object, which is the same for the others except for `object` and
    // `first_item`.
    sight: Sight,
    // Where the objects start in `members`.
    first_member: u32,
    count: u32,
    // The row of `sights` for the first object.
    first_sight: u32,
    // The number of rows in `spreads`, whose buffer can be longer. The same in every row.
    rows: u32,
}

@group(0) @binding(0) var<storage, read> spreads: array<Spread>;
// Rows of `objects`.
@group(0) @binding(1) var<storage, read> members: array<u32>;
@group(0) @binding(2) var<storage, read_write> sights: array<Sight>;

// Use one workgroup per row of `spreads`.
@compute @workgroup_size(THREADS)
fn spread(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) thread: u32) {
    let i = id.y * ROW + id.x;
    if i >= spreads[0].rows || thread >= spreads[i].count { return; }
    var sight = spreads[i].sight;
    sight.object = members[spreads[i].first_member + thread];
    sight.first_item += thread * sight.boxes;
    sights[spreads[i].first_sight + thread] = sight;
}
