// Compress a baked voxel field. Write the four header words on the host first.
// Run copy_blocks to keep all block entries. To omit empty blocks, run group_blocks,
// rank and fill_groups in that order. Finish with records to write the voxels.
import package::half::pack_nearest;
import package::sum::running_sum;

struct Params {
    // Size of the field in blocks.
    dims: vec3u,
    // Input and output lengths in 32-bit words per voxel.
    stride: u32,
    output_stride: u32,
    flags: u32,
    // Word offsets for the voxel data and the end of the block directory.
    payload: u32,
    end: u32,
    // Number of occupied cells.
    cells: u32,
    // The first block, group or pair of voxels for this dispatch.
    start: u32,
}
const CONSTANT: u32 = 1u;
const NORMALS: u32 = 2u;
const HALF: u32 = 4u;
const PREFIX: u32 = 4u;

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> field: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

fn block_count() -> u32 { return params.dims.x * params.dims.y * params.dims.z; }

@compute @workgroup_size(64)
fn copy_blocks(@builtin(global_invocation_id) id: vec3u) {
    let block = params.start + id.x;
    if block >= block_count() { return; }
    for (var k = 0u; k < 3u; k++) { output[PREFIX + 3u * block + k] = field[3u * block + k]; }
}

// Each group covers 4×4×4 blocks. Its 64-bit mask marks occupied blocks.
// The next word eventually points to the first entry for those blocks.
fn groups() -> vec3u { return (params.dims + 3u) / 4u; }
fn group_count() -> u32 {
    let g = groups();
    return g.x * g.y * g.z;
}
struct Block { filled: bool, at: u32 }
fn block_in(group: u32, lane: u32) -> Block {
    let g = groups();
    let corner = vec3u(group % g.x, (group / g.x) % g.y, group / g.x / g.y);
    let b = 4u * corner + vec3u(lane % 4u, (lane / 4u) % 4u, lane / 16u);
    if any(b >= params.dims) { return Block(false, 0u); }
    let at = 3u * (b.x + params.dims.x * (b.y + params.dims.y * b.z));
    return Block((field[at] | field[at + 1u]) != 0u, at);
}

var<workgroup> bits: array<atomic<u32>, 2>;
@compute @workgroup_size(64)
fn group_blocks(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let group = params.start + id.x;
    if block_in(group, lane).filled { atomicOr(&bits[lane / 32u], 1u << (lane % 32u)); }
    workgroupBarrier();
    if lane != 0u { return; }
    let low = atomicLoad(&bits[0]);
    let high = atomicLoad(&bits[1]);
    let entry = PREFIX + 3u * group;
    output[entry] = low;
    output[entry + 1u] = high;
    output[entry + 2u] = countOneBits(low) + countOneBits(high);
}

// Replace each group's count with the number of occupied blocks in earlier groups.
@compute @workgroup_size(256)
fn rank(@builtin(local_invocation_index) lane: u32) {
    _ = running_sum(&output, group_count(), 3u, PREFIX + 2u, lane);
}

@compute @workgroup_size(64)
fn fill_groups(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let group = params.start + id.x;
    let entry = PREFIX + 3u * group;
    let low = output[entry];
    let high = output[entry + 1u];
    let first = PREFIX + 3u * (group_count() + output[entry + 2u]);
    // All threads must read the count before lane zero replaces it with a word offset.
    storageBarrier();
    workgroupBarrier();
    if lane == 0u { output[entry + 2u] = first; }
    let block = block_in(group, lane);
    if !block.filled { return; }
    let bit = lane % 32u;
    let own = select(high, low, lane < 32u);
    let before = countOneBits(own & ((1u << bit) - 1u)) + select(countOneBits(low), 0u, lane < 32u);
    for (var k = 0u; k < 3u; k++) { output[first + 3u * before + k] = field[block.at + k]; }
}

// Rounds halves away from zero.
fn nearest(x: f32) -> f32 { return sign(x) * floor(abs(x) + 0.5); }
fn unsigned_byte(x: f32) -> u32 { return u32(clamp(nearest(x * 254.), 1., 255.)); }
fn signed_byte(x: f32) -> u32 { return u32(i32(nearest(x * 127.))) & 255u; }

// Write one voxel. Return its 16-bit density for formats that store densities separately.
fn record(id: u32) -> u32 {
    let old = 3u * block_count() + params.stride * id;
    var to = params.payload + params.output_stride * id;
    if (params.flags & CONSTANT) == 0u {
        output[to] = field[old];
        to++;
    }
    var rate = 0u;
    let half = (params.flags & HALF) != 0u;
    if half { rate = pack_nearest(vec2f(bitcast<f32>(field[old + 4u]), 0.)); }
    if (params.flags & NORMALS) != 0u {
        let ab = unpack2x16float(field[old + 1u]);
        let ce = unpack2x16float(field[old + 2u]);
        let fg = unpack2x16float(field[old + 3u]);
        var last = rate;
        if params.stride == 6u { last = field[old + 5u] & 65535u; }
        output[to] = unsigned_byte(ab.x) | (unsigned_byte(ce.y) << 8u)
            | (unsigned_byte(fg.y) << 16u) | (signed_byte(ab.y) << 24u);
        output[to + 1u] = signed_byte(ce.x) | (signed_byte(fg.x) << 8u) | (last << 16u);
        if !half { output[to + 2u] = field[old + 4u]; }
        return 0u;
    }
    for (var k = 0u; k < 3u; k++) { output[to + k] = field[old + 1u + k]; }
    if !half {
        for (var k = 4u; k < params.stride; k++) { output[to + k - 1u] = field[old + k]; }
    }
    return rate;
}

// Keep each pair on one thread so two threads never write the same density word.
@compute @workgroup_size(64)
fn records(@builtin(global_invocation_id) id: vec3u) {
    let first = 2u * (params.start + id.x);
    if first >= params.cells { return; }
    var rates = record(first);
    if first + 1u < params.cells { rates |= record(first + 1u) << 16u; }
    if (params.flags & (HALF | NORMALS)) == HALF { output[params.end + first / 2u] = rates; }
}
