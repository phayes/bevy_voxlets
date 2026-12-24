// Pack baked cells for drawing. Each 4×4×4 block has a three-word header containing a
// 64-bit occupancy mask and the number of filled cells in preceding blocks. All headers
// come first, followed by the filled cells in block order.
//
// Run `rank` on the marked cells, then `list` them for baking. After baking, run `keep` to
// drop the cells that turned out empty, `rank` again, and `pack`.
import package::sum::running_sum;

struct Params {
    // Size of the field in blocks.
    dims: vec3u,
    // Words in each packed cell. Five for one density, six for one per axis.
    stride: u32,
    // The first block for this dispatch. Each workgroup takes one.
    start: u32,
    // Word offset of this field's report.
    slot: u32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> headers: array<u32>;

// Each report stores the cell count, flags, nonempty block count, minimum and maximum
// packed colours, then lower and upper cell coordinates. Bit 0 flags invalid cells,
// bit 1 flags densities outside the normal half-precision range and bit 2 flags shading
// values that cannot be packed into bytes.
@group(0) @binding(2) var<storage, read_write> report: array<atomic<u32>>;
const INVALID: u32 = 1u;
const NOT_HALF: u32 = 2u;
const NOT_BYTES: u32 = 4u;

fn block_count() -> u32 { return params.dims.x * params.dims.y * params.dims.z; }

// Replace each block's cell count with the number of filled cells in earlier blocks.
@compute @workgroup_size(256)
fn rank(@builtin(local_invocation_index) lane: u32) {
    let total = running_sum(&headers, block_count(), 3u, 2u, lane);
    if lane == 0u { atomicStore(&report[params.slot], total); }
}

struct Place { filled: bool, index: u32 }
// Check the occupancy bit and count preceding cells to find the packed index.
fn place(header: vec3u, cell: u32) -> Place {
    let low = cell < 32u;
    let word = select(header.y, header.x, low);
    let bit = cell % 32u;
    let below = countOneBits(word & ((1u << bit) - 1u)) + select(countOneBits(header.x), 0u, low);
    return Place(((word >> bit) & 1u) != 0u, header.z + below);
}

@group(0) @binding(3) var<storage, read> marked: array<u32>;
@group(0) @binding(4) var<storage, read_write> cells: array<u32>;
fn marked_header(block: u32) -> vec3u {
    return vec3u(marked[3u * block], marked[3u * block + 1u], marked[3u * block + 2u]);
}

// List marked cells by their original grid indices.
@compute @workgroup_size(64)
fn list(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let block = params.start + group.x;
    let at = place(marked_header(block), lane);
    if at.filled { cells[at.index] = 64u * block + lane; }
}

struct Cell { rgb: u32, ab: u32, ce: u32, fg: u32, k: u32, z: u32 }
@group(0) @binding(5) var<storage, read> records: array<Cell>;

var<workgroup> bits: array<atomic<u32>, 2>;
var<workgroup> problems: atomic<u32>;
var<workgroup> least: array<atomic<u32>, 4>;
var<workgroup> most: array<atomic<u32>, 4>;

fn finite_halves(v: u32) -> bool {
    return (v & 0x7c00u) != 0x7c00u && (v & 0x7c000000u) != 0x7c000000u;
}
fn check(cell: Cell) -> u32 {
    let ab = unpack2x16float(cell.ab);
    let ce = unpack2x16float(cell.ce);
    let fg = unpack2x16float(cell.fg);
    let across = vec3f(ab.x, ce.y, fg.y);
    let between = vec3f(ab.y, ce.x, fg.x);
    var valid = finite_halves(cell.ab) && finite_halves(cell.ce) && finite_halves(cell.fg)
        && all(across > vec3f(0.)) && all(across <= vec3f(2.)) && all(abs(between) <= vec3f(2.));
    var result = 0u;
    if params.stride == 5u {
        let k = bitcast<f32>(cell.k);
        valid = valid && (cell.k & 0x7f800000u) != 0x7f800000u && k > 0.;
        // Accept positive normal half-precision values from the smallest to the largest.
        if !(k >= 0.00006103515625 && k <= 65504.) { result |= NOT_HALF; }
    } else {
        let k = vec3f(unpack2x16float(cell.k), unpack2x16float(cell.z).x);
        valid = valid && finite_halves(cell.k) && finite_halves(cell.z) && all(k >= vec3f(0.))
            && any(k > vec3f(0.));
    }
    if !valid { result |= INVALID; }
    if any(across < vec3f(0.5 / 254.)) || any(across > vec3f(255. / 254.)) || any(abs(between) > vec3f(1.)) {
        result |= NOT_BYTES;
    }
    return result;
}

// Mark nonempty baked cells and collect validation flags, colour ranges and bounds.
@compute @workgroup_size(64)
fn keep(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let block = params.start + group.x;
    let at = place(marked_header(block), lane);
    if lane == 0u {
        for (var k = 0u; k < 4u; k++) { atomicStore(&least[k], 0xffffffffu); }
    }
    workgroupBarrier();
    if at.filled {
        let cell = records[at.index];
        if (cell.k | cell.z) != 0u {
            atomicOr(&bits[lane / 32u], 1u << (lane % 32u));
            atomicOr(&problems, check(cell));
            let row = block / params.dims.x;
            let corner = vec3u(block % params.dims.x, row % params.dims.y, row / params.dims.y);
            let own = vec4u(cell.rgb, 4u * corner + vec3u(lane % 4u, (lane / 4u) % 4u, lane / 16u));
            for (var k = 0u; k < 4u; k++) {
                atomicMin(&least[k], own[k]);
                atomicMax(&most[k], own[k]);
            }
        }
    }
    workgroupBarrier();
    if lane != 0u { return; }
    let low = atomicLoad(&bits[0]);
    let high = atomicLoad(&bits[1]);
    headers[3u * block] = low;
    headers[3u * block + 1u] = high;
    headers[3u * block + 2u] = countOneBits(low) + countOneBits(high);
    if (low | high) == 0u { return; }
    let slot = params.slot;
    atomicOr(&report[slot + 1u], atomicLoad(&problems));
    atomicAdd(&report[slot + 2u], 1u);
    atomicMin(&report[slot + 3u], atomicLoad(&least[0]));
    atomicMax(&report[slot + 4u], atomicLoad(&most[0]));
    for (var k = 0u; k < 3u; k++) {
        atomicMin(&report[slot + 5u + k], atomicLoad(&least[k + 1u]));
        atomicMax(&report[slot + 8u + k], atomicLoad(&most[k + 1u]));
    }
}

@group(0) @binding(6) var<storage, read> kept: array<u32>;
@group(0) @binding(7) var<storage, read_write> field: array<u32>;

// Write the final headers and copy only the cells that survived baking.
@compute @workgroup_size(64)
fn pack(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let block = params.start + group.x;
    let header = vec3u(kept[3u * block], kept[3u * block + 1u], kept[3u * block + 2u]);
    if lane < 3u { field[3u * block + lane] = header[lane]; }
    let to = place(header, lane);
    if !to.filled { return; }
    let cell = records[place(marked_header(block), lane).index];
    let base = 3u * block_count() + params.stride * to.index;
    field[base] = cell.rgb;
    field[base + 1u] = cell.ab;
    field[base + 2u] = cell.ce;
    field[base + 3u] = cell.fg;
    field[base + 4u] = cell.k;
    if params.stride == 6u { field[base + 5u] = cell.z; }
}
