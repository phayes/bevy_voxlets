// Adds up a list in one workgroup of 256 threads.
var<workgroup> sums: array<u32, 256>;
var<workgroup> whole: u32;

// Replaces each value with the sum of those before it, and returns the sum of them all.
// Value `i` is at `stride * i + offset`. Every thread must call this together.
fn running_sum(values: ptr<storage, array<u32>, read_write>, count: u32, stride: u32, offset: u32, lane: u32) -> u32 {
    let share = (count + 255u) / 256u;
    let first = min(count, lane * share);
    let end = min(count, first + share);
    var total = 0u;
    for (var i = first; i < end; i++) { total += (*values)[stride * i + offset]; }
    sums[lane] = total;
    workgroupBarrier();
    if lane == 0u {
        var running = 0u;
        for (var i = 0u; i < 256u; i++) {
            let own = sums[i];
            sums[i] = running;
            running += own;
        }
        whole = running;
    }
    let result = workgroupUniformLoad(&whole);
    var running = sums[lane];
    for (var i = first; i < end; i++) {
        let own = (*values)[stride * i + offset];
        (*values)[stride * i + offset] = running;
        running += own;
    }
    return result;
}
