// Shared by Bevy's deferred pass and forward renderers. Clear before
// inserting. Bind the same buffer read-only in the subsequent pass.
// The first two words hold the overflow flag and allocated node count.
// Match TILE and INLINE in voxlets_core::tiles.
const TILE: u32 = 8u;
const CAP: u32 = 64u;
@group(0) @binding(15) var<storage, read_write> write_bins: array<atomic<u32>>;
@group(0) @binding(17) var<storage, read> bins: array<u32>;

fn tile_grid(size:vec2u)->vec2u { return (size + TILE - 1u) / TILE; }
fn bucket(tile:vec2u,size:vec2u)->u32 {
    return 2u + (tile.x + tile.y * tile_grid(size).x) * (CAP + 2u);
}
fn insert_rect(lo:vec2f,hi:vec2f,size:vec2f,id:u32) {
    if any(hi <= vec2f(0.)) || any(lo >= size) { return; }
    let first = vec2u(floor(max(lo, vec2f(0.)))) / TILE;
    let last = tile_grid(vec2u(ceil(min(hi, size))));
    let shape = tile_grid(vec2u(size));
    let pool = 2u + shape.x * shape.y * (CAP + 2u);
    for (var y = first.y; y < last.y; y++) {
        for (var x = first.x; x < last.x; x++) {
            let k = bucket(vec2u(x,y),vec2u(size));
            let slot = atomicAdd(&write_bins[k],1u);
            if slot < CAP {
                atomicStore(&write_bins[k + slot + 2u],id);
            } else {
                let n = atomicAdd(&write_bins[1],1u);
                if n >= (arrayLength(&write_bins) - pool) / 2u {
                    // Never consume a partial list. Fall back for the entire view.
                    atomicStore(&write_bins[0],1u);
                    return;
                }
                let node = pool + 2u * n;
                let prev = atomicExchange(&write_bins[k+1u],node);
                atomicStore(&write_bins[node],id);
                atomicStore(&write_bins[node+1u],prev);
            }
        }
    }
}
fn candidate(k:u32,j:u32,node:ptr<function,u32>)->u32 {
    if j < CAP {return bins[k+2u+j];}
    let i = *node;
    *node = bins[i+1u];
    return bins[i];
}

// Sort the inline prefix of one bucket. Dispatch CAP lanes per tile.
// Each active lane reads its own slot and supplies a conservative entry
// depth (smaller is nearer). All lanes must call, including unused slots.
// Keep the original ID for stochastic keys, material lookup and depth ties.
var<workgroup> entry_depth: array<f32,CAP>;
fn order_inline(k:u32, lane:u32, count:u32, id:u32, depth:f32) {
    order_range(k+2u,lane,count,id,depth);
}

// Sort up to CAP IDs at an arbitrary list offset. All lanes participate.
fn order_range(start:u32, lane:u32, count:u32, id:u32, depth:f32) {
    let n = min(count,CAP);
    if lane < n {entry_depth[lane]=depth;}
    workgroupBarrier();
    // Finish reading the original IDs before overwriting any inline slot.
    storageBarrier();
    if lane >= n {return;}
    var rank=0u;
    for (var i=0u; i<n; i++) {
        let z=entry_depth[i];
        rank+=u32(z<depth || (z==depth && i<lane));
    }
    atomicStore(&write_bins[start+rank],id);
}

// Contiguous alternative to the inline and linked layout above. Clear the
// two global words and three words per tile (count, base, fill cursor).
// Dispatch count, reserve and fill in order. Use identical pixel bounds in
// both rectangle passes. IDs can reuse the entire remaining allocation.
fn list_header(tile:vec2u,size:vec2u)->u32 {
    return 2u + 3u * (tile.x + tile.y * tile_grid(size).x);
}

fn count_rect(lo:vec2f,hi:vec2f,size:vec2f) {
    let first = vec2u(floor(max(lo,vec2f(0.)))) / TILE;
    let last = tile_grid(vec2u(ceil(min(hi,size))));
    for (var y = first.y; y < last.y; y++) {
        for (var x = first.x; x < last.x; x++) {
            let k = list_header(vec2u(x,y),vec2u(size));
            atomicAdd(&write_bins[k],1u);
        }
    }
}

// One reservation per nonempty tile. The order of the lists in memory
// has no effect on the order of candidates within a tile. A failed
// reservation leaves the base at zero and requests a full-view fallback.
fn reserve_list(tile:vec2u,size:vec2u) {
    let shape = tile_grid(size);
    if any(tile >= shape) {return;}
    let k = list_header(tile,size);
    let count = atomicLoad(&write_bins[k]);
    if count == 0u {return;}
    let pool = 2u + 3u * shape.x * shape.y;
    let capacity = arrayLength(&write_bins) - pool;
    let start = atomicAdd(&write_bins[1],count);
    if start > capacity || count > capacity - start {
        atomicStore(&write_bins[0],1u);
        return;
    }
    atomicStore(&write_bins[k+1u],pool+start);
}

fn fill_rect(lo:vec2f,hi:vec2f,size:vec2f,id:u32) {
    let first = vec2u(floor(max(lo,vec2f(0.)))) / TILE;
    let last = tile_grid(vec2u(ceil(min(hi,size))));
    for (var y = first.y; y < last.y; y++) {
        for (var x = first.x; x < last.x; x++) {
            let k = list_header(vec2u(x,y),vec2u(size));
            let slot = atomicAdd(&write_bins[k+2u],1u);
            let base = atomicLoad(&write_bins[k+1u]);
            if base != 0u {atomicStore(&write_bins[base+slot],id);}
        }
    }
}
