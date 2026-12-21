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
    atomicStore(&write_bins[k+2u+rank],id);
}
