// Pack baked cells for drawing. Each 4×4×4 block has a three-word header. It starts with a
// 64-bit occupancy mask. The third word is the number of filled cells in preceding blocks or,
// in empty blocks, how far rays can jump from there. All headers come first, followed by the
// filled cells in block order.
//
// Run `rank` on the marked cells, then `list` them for baking. After baking, run `keep` to
// drop the cells that turned out empty and some of a solid field's thin ones. Then `rank` again
// and `pack`. Finish with `jump_x`, `jump_y` and `jump_z`.
import package::half::pack_nearest;
import package::jitter::jitter;
import lodlets::layout::sum::running_sum;

struct Params {
    // Size of the field in blocks.
    dims: vec3u,
    // Words in each packed cell. Five for one density, six for one per axis.
    stride: u32,
    // The first block for this dispatch. Each workgroup takes one.
    start: u32,
    // Word offset of this field's report.
    slot: u32,
    // Width of a cell.
    edge: f32,
    // Decides which cells a solid field keeps. Pass a different seed for each field.
    seed: u32,
    // Whether to make some cells opaque and drop the others.
    solid: u32,
}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> headers: array<u32>;

// Each report lists the cell count, flags, packed colour range and cell bounds.
// Bit 0 flags invalid cells. Bit 1 flags densities outside the normal half-precision range.
// Bit 2 flags shading values that won't fit in bytes.
// Bit 3 means at least one marked cell still needs tracing.
@group(0) @binding(2) var<storage, read_write> report: array<atomic<u32>>;
const INVALID: u32 = 1u;
const NOT_HALF: u32 = 2u;
const NOT_BYTES: u32 = 4u;
const UNTRACED: u32 = 8u;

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
// `bake.wesl` sets this bit in `Cell.z` to distinguish empty cells from untraced ones.
const TRACED: u32 = 0x80000000u;
// Marks a filled cell in `Cell.z`. Must match `FILLED` in `bake.wesl`.
const FILLED: u32 = 0x40000000u;

// Returns a copy without the flags so only density values remain in `Cell.z`.
fn record(index: u32) -> Cell {
    var cell = records[index];
    cell.z &= ~(TRACED | FILLED);
    return cell;
}

// The next two functions must match `solid` in `cpu.rs`.

// Scales the density that decides how many cells a solid field keeps.
const SHARE: f32 = 0.55;
// Optical depth across an opaque cell.
const OPAQUE: f32 = 1000.;

// Solid mode always keeps filled cells. It drops other cells at random,
// more often where surfaces are thin.
fn stays(cell: Cell, filled: bool, id: u32) -> bool {
    if (cell.k | cell.z) == 0u { return false; }
    if params.solid == 0u || filled { return true; }
    var density = bitcast<f32>(cell.k);
    if params.stride == 6u {
        let k = vec3f(unpack2x16float(cell.k), unpack2x16float(cell.z).x);
        density = sqrt(dot(k, k) / 3.);
    }
    // Keep dense cells more often.
    let chance = 1. - exp(-SHARE * density * params.edge);
    return jitter(params.seed ^ (id * 0x9e3779b9u)) < chance;
}

// The final version of a cell that stays.
fn finished(cell: Cell) -> Cell {
    if params.solid == 0u { return cell; }
    var own = cell;
    let opaque = min(OPAQUE / params.edge, 65504.);
    own.k = bitcast<u32>(opaque);
    if params.stride == 6u {
        own.k = pack_nearest(vec2f(opaque));
        own.z = pack_nearest(vec2f(opaque, 0.));
    }
    return own;
}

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

// Mark the baked cells that stay and collect validation flags, colour ranges and bounds.
@compute @workgroup_size(64)
fn keep(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let block = params.start + group.x;
    let at = place(marked_header(block), lane);
    if lane == 0u {
        for (var k = 0u; k < 4u; k++) { atomicStore(&least[k], 0xffffffffu); }
    }
    workgroupBarrier();
    if at.filled {
        let flags = records[at.index].z;
        if (flags & TRACED) == 0u { atomicOr(&problems, UNTRACED); }
        let baked = record(at.index);
        if stays(baked, (flags & FILLED) != 0u, 64u * block + lane) {
            let cell = finished(baked);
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
    let slot = params.slot;
    atomicOr(&report[slot + 1u], atomicLoad(&problems));
    if (low | high) == 0u { return; }
    atomicMin(&report[slot + 2u], atomicLoad(&least[0]));
    atomicMax(&report[slot + 3u], atomicLoad(&most[0]));
    for (var k = 0u; k < 3u; k++) {
        atomicMin(&report[slot + 4u + k], atomicLoad(&least[k + 1u]));
        atomicMax(&report[slot + 7u + k], atomicLoad(&most[k + 1u]));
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
    let cell = finished(record(place(marked_header(block), lane).index));
    let base = 3u * block_count() + params.stride * to.index;
    field[base] = cell.rgb;
    field[base + 1u] = cell.ab;
    field[base + 2u] = cell.ce;
    field[base + 3u] = cell.fg;
    field[base + 4u] = cell.k;
    if params.stride == 6u { field[base + 5u] = cell.z; }
}

// The next three passes find the largest empty cube that starts at each block, for each of
// eight directions. Bit 0 of a direction is set towards positive X, bit 1 for Y and bit 2 for Z.
// Run them in order after `pack`. They overwrite `headers`.

// The furthest jump that fits in four bits. Everything outside the field is empty.
const MOST: i32 = 15;

fn block_at(b: vec3u) -> u32 { return b.x + params.dims.x * (b.y + params.dims.y * b.z); }
fn corner_of(block: u32) -> vec3u {
    let row = block / params.dims.x;
    return vec3u(block % params.dims.x, row % params.dims.y, row / params.dims.y);
}
fn is_filled(block: u32) -> bool { return (field[3u * block] | field[3u * block + 1u]) != 0u; }
fn jump_in(word: u32, direction: u32) -> u32 { return (word >> (4u * direction)) & 15u; }

// Two directions along X, with four bits each.
@compute @workgroup_size(1)
fn jump_x(@builtin(workgroup_id) group: vec3u) {
    let block = params.start + group.x;
    let b = vec3i(corner_of(block));
    var word = 0u;
    for (var direction = 0u; direction < 2u; direction++) {
        let step = 2 * i32(direction) - 1;
        var jump = 0;
        for (; jump < MOST; jump++) {
            let x = b.x + step * jump;
            if x < 0 || x >= i32(params.dims.x) { jump = MOST; break; }
            if is_filled(block_at(vec3u(vec3i(x, b.yz)))) { break; }
        }
        word |= u32(jump) << (4u * direction);
    }
    headers[3u * block] = word;
}

// Four directions across X and Y.
@compute @workgroup_size(1)
fn jump_y(@builtin(workgroup_id) group: vec3u) {
    let block = params.start + group.x;
    let b = vec3i(corner_of(block));
    var word = 0u;
    for (var direction = 0u; direction < 4u; direction++) {
        let step = 2 * i32(direction >> 1u) - 1;
        var jump = u32(MOST);
        for (var k = 0; k < i32(jump); k++) {
            let y = b.y + step * k;
            if y < 0 || y >= i32(params.dims.y) { break; }
            let along = headers[3u * block_at(vec3u(vec3i(b.x, y, b.z)))];
            jump = min(jump, max(u32(k), jump_in(along, direction & 1u)));
        }
        word |= jump << (4u * direction);
    }
    headers[3u * block + 1u] = word;
}

// All eight directions.
@compute @workgroup_size(1)
fn jump_z(@builtin(workgroup_id) group: vec3u) {
    let block = params.start + group.x;
    if is_filled(block) { return; }
    let b = vec3i(corner_of(block));
    var word = 0u;
    for (var direction = 0u; direction < 8u; direction++) {
        let step = 2 * i32(direction >> 2u) - 1;
        var jump = u32(MOST);
        for (var k = 0; k < i32(jump); k++) {
            let z = b.z + step * k;
            if z < 0 || z >= i32(params.dims.z) { break; }
            let along = headers[3u * block_at(vec3u(vec3i(b.xy, z))) + 1u];
            jump = min(jump, max(u32(k), jump_in(along, direction & 3u)));
        }
        word |= jump << (4u * direction);
    }
    field[3u * block + 2u] = word;
}
