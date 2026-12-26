// Compress a baked voxel field. Write the four header words on the host first.
// Run copy_blocks for the block entries and records for the voxels, in any order.
import package::half::pack_nearest;

struct Params {
    // Size of the field in blocks.
    dims: vec3u,
    // Input and output lengths in 32-bit words per voxel.
    stride: u32,
    output_stride: u32,
    flags: u32,
    // Word offsets for the voxel data and the end of the block entries.
    payload: u32,
    end: u32,
    // Number of occupied cells.
    cells: u32,
    // The first block or pair of voxels for this dispatch.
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
