//! Shared scene candidates. Keep the regular batches as the fallback for
//! unsupported devices, oversized views and views that opt out.
use super::*;
use std::time::Instant;
use wgpu as w;

const TILE: u32 = 16;
const SCRATCH_LIMIT: usize = 64 * 1024 * 1024;
pub(crate) struct ViewIndex {
    pub words: Buffer,
    pub tiles: u32,
    pub tlas: Option<w::Tlas>,
}

struct Arena {
    sources: Vec<(Key, Buffer)>,
    offsets: HashMap<Key, u32>,
    packed: Buffer,
}

#[derive(Default)]
pub(super) struct Storage {
    arena: Option<Arena>,
    cube: Option<w::Blas>,
    recycled: HashMap<Entity, w::Tlas>,
}

impl Storage {
    pub(super) fn recycle(&mut self, draws: &mut HashMap<Entity, Vec<Batch>>) {
        self.recycled.clear();
        if self.cube.is_some() {
            for (&view, batches) in draws.iter_mut() {
                if let Some(tlas) = batches
                    .first_mut()
                    .and_then(|b| b.index.as_mut())
                    .and_then(|i| i.tlas.take())
                {
                    self.recycled.insert(view, tlas);
                }
            }
        }
        draws.clear();
    }
}

// One storage binding across assets and levels, including simultaneous
// fade partners. Repack on eviction, admission or replacement, never on
// mere transform changes. Buffer identity distinguishes hot reloads.
fn pack(
    storage: &mut Option<Arena>,
    resident: &HashMap<Key, Resident>,
    dev: &w::Device,
    queue: &w::Queue,
    limit: usize,
) -> bool {
    if storage.as_ref().is_some_and(|a| {
        a.sources.len() == resident.len()
            && a.sources
                .iter()
                .all(|(k, b)| resident.get(k).is_some_and(|r| r.buffer == *b))
    }) {
        return true;
    }
    *storage = None;
    let size: u64 = resident.values().map(|r| r.buffer.size()).sum();
    if size == 0 || size > limit as u64 {
        return false;
    }
    let packed = dev.create_buffer(&w::BufferDescriptor {
        label: Some("Voxlets packed scene fields"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut sources = Vec::with_capacity(resident.len());
    let mut offsets = HashMap::new();
    let mut encoder = dev.create_command_encoder(&default());
    let mut cursor = 0;
    for (&k, r) in resident {
        offsets.insert(k, (cursor / 4) as u32);
        sources.push((k, r.buffer.clone()));
        encoder.copy_buffer_to_buffer(&r.buffer, 0, &packed, cursor, r.buffer.size());
        cursor += r.buffer.size();
    }
    queue.submit([encoder.finish()]);
    *storage = Some(Arena {
        sources,
        offsets,
        packed,
    });
    true
}

// A single unit box BLAS fits every asset. Expand the broad phase slightly
// at grazing angles. The original ray/grid intersection decides coverage.
fn unit_box(dev: &w::Device, queue: &w::Queue) -> w::Blas {
    let lo = -0.0001f32;
    let hi = 1. - lo;
    let boxes = dev.create_buffer_init(&w::util::BufferInitDescriptor {
        label: Some("Voxlets unit bounds"),
        contents: bytemuck::cast_slice(&[lo, lo, lo, hi, hi, hi]),
        usage: BufferUsages::BLAS_INPUT,
    });
    let size = w::BlasAABBGeometrySizeDescriptor {
        primitive_count: 1,
        flags: w::AccelerationStructureGeometryFlags::empty(),
    };
    let blas = dev.create_blas(
        &w::CreateBlasDescriptor {
            label: Some("Voxlets shared box"),
            flags: w::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: w::AccelerationStructureUpdateMode::Build,
        },
        w::BlasGeometrySizeDescriptors::AABBs {
            descriptors: vec![size.clone()],
        },
    );
    let mut encoder = dev.create_command_encoder(&default());
    encoder.build_acceleration_structures(
        [&w::BlasBuildEntry {
            blas: &blas,
            geometry: w::BlasGeometries::AabbGeometries(vec![w::BlasAabbGeometry {
                size: &size,
                aabb_buffer: &boxes,
                stride: 24,
                primitive_offset: 0,
            }]),
        }],
        [],
    );
    queue.submit([encoder.finish()]);
    blas
}

fn box_matrix(i: &GpuInstance) -> Mat4 {
    Mat4::from_cols_array(&i.model)
        * Mat4::from_scale_rotation_translation(
            UVec3::from_array(i.dims).as_vec3() * i.edge,
            Quat::IDENTITY,
            Vec3::from_array(i.lower),
        )
}

fn tlas(dev: &w::Device, cube: &w::Blas, old: Option<w::Tlas>, items: &[GpuInstance]) -> w::Tlas {
    let mut t = old
        .filter(|t| t.get().len() >= items.len())
        .unwrap_or_else(|| {
            dev.create_tlas(&w::CreateTlasDescriptor {
                label: Some("Voxlets view boxes"),
                max_instances: (items.len() as u32)
                    .next_power_of_two()
                    .min(dev.limits().max_tlas_instance_count),
                flags: w::AccelerationStructureFlags::PREFER_FAST_BUILD,
                // wgpu-core 30 rebuilds even in PreferUpdate mode. Reuse the
                // allocation, but charge the full build to every moving view.
                update_mode: w::AccelerationStructureUpdateMode::Build,
            })
        });
    for (id, item) in items.iter().enumerate() {
        let transform = box_matrix(item).transpose().to_cols_array();
        t[id] = Some(w::TlasInstance::new(
            cube,
            transform[..12].try_into().unwrap(),
            id as u32,
            255,
        ));
    }
    for id in items.len()..t.get().len() {
        t[id] = None;
    }
    t
}

fn tile_range(rect: [f32; 4], size: UVec2) -> impl Iterator<Item = usize> {
    let [x, y, z, w] = rect;
    let grid = (size + TILE - 1) / TILE;
    let scale = size.as_vec2() / (2 * TILE) as f32;
    let lo = (Vec2::new(1. + x, 1. - w) * scale)
        .floor()
        .as_uvec2()
        .min(grid);
    let hi = (Vec2::new(1. + z, 1. - y) * scale)
        .ceil()
        .as_uvec2()
        .min(grid);
    (lo.y..hi.y).flat_map(move |j| (lo.x..hi.x).map(move |i| (i + j * grid.x) as usize))
}

// CPU count, prefix sum and scatter. Both paths draw only nonempty
// screen tiles. The ray path needs the mask but no per-tile candidate IDs.
fn bins(
    items: &[(u32, GpuInstance)],
    size: UVec2,
    ray: bool,
    limit: usize,
) -> Option<(Vec<u32>, u32)> {
    let grid = (size + TILE - 1) / TILE;
    let n = grid.x as usize * grid.y as usize;
    if size.min_element() == 0 || grid.max_element() > 65535 || n > limit / 4 {
        return None;
    }
    let mut counts = vec![0u32; n];
    let mut total = 0;
    for (_, item) in items {
        for tile in tile_range(item.rect, size) {
            counts[tile] += 1;
            total += usize::from(!ray);
            if total > limit / 4 {
                return None;
            }
        }
    }
    let active = counts.iter().filter(|&&c| c != 0).count();
    let first = 1 + items.len();
    let mut cursor = first + 3 * active;
    if active == 0 || cursor + total > limit / 4 {
        return None;
    }
    let mut words = Vec::with_capacity(cursor + total);
    words.push(first as u32);
    words.extend(items.iter().map(|(base, _)| *base));
    for (tile, count) in counts.iter_mut().enumerate() {
        if *count == 0 {
            continue;
        }
        let x = tile as u32 % grid.x;
        let y = tile as u32 / grid.x;
        let start = cursor as u32;
        if !ray {
            cursor += *count as usize;
        }
        words.extend([x | (y << 16), start, cursor as u32]);
        *count = start;
    }
    if !ray {
        words.resize(cursor, 0);
        for (id, (_, item)) in items.iter().enumerate() {
            for tile in tile_range(item.rect, size) {
                words[counts[tile] as usize] = id as u32;
                counts[tile] += 1;
            }
        }
    }
    Some((words, active as u32))
}

pub(super) fn prepare(
    cache: &mut Cache,
    batches: &mut HashMap<(Entity, Key), Vec<GpuInstance>>,
    views: &Views,
    stats: &mut VoxletStats,
    dev: &w::Device,
    queue: &w::Queue,
) {
    let indexed = |shadow| {
        matches!(
            cache.settings.for_view(shadow),
            VoxletTraversal::TileLists | VoxletTraversal::RayQuery
        )
    };
    if cache.method != VoxletExperiment::Off || (!indexed(false) && !indexed(true)) {
        cache.index = default();
        return;
    }
    let start = Instant::now();
    let limits = dev.limits();
    let limit = (limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size) as usize)
        .min(SCRATCH_LIMIT);
    let supported = dev.features().contains(w::Features::EXPERIMENTAL_RAY_QUERY);
    let can_pack = [false, true].into_iter().any(|s| {
        indexed(s) && (supported || cache.settings.for_view(s) != VoxletTraversal::RayQuery)
    });
    if !can_pack || !pack(&mut cache.index.arena, &cache.buffers, dev, queue, limit) {
        stats.index_fallback_views = views
            .iter()
            .filter(|(v, _, s)| indexed(*s) && batches.keys().any(|(id, _)| id == v))
            .count();
        cache.index = default();
        return;
    }
    let arena = cache.index.arena.as_ref().unwrap();
    stats.packed_bytes = arena.packed.size() as usize;
    for (view_id, view, shadow) in views {
        if !indexed(shadow) {
            continue;
        }
        let ray = cache.settings.for_view(shadow) == VoxletTraversal::RayQuery;
        let mut data = Vec::new();
        for (&(v, key), entries) in batches.iter() {
            if v == view_id {
                let base = arena.offsets[&key];
                data.extend(entries.iter().map(|i| (base, *i)));
            }
        }
        let count = data.len();
        if count == 0 {
            continue;
        }
        stats.index_fallback_views += 1;
        if (ray && !supported)
            || count * size_of::<GpuInstance>() > limit
            || (ray && count > limits.max_tlas_instance_count.min(1 << 24) as usize)
        {
            continue;
        }
        // A lower bound on forward depth only prioritizes likely hits.
        // Interleaved boxes can still win and are always intersected.
        let eye = view.world_from_view.to_matrix().inverse();
        data.sort_by_cached_key(|(_, i)| {
            let z = (eye * box_matrix(i)).row(2);
            let depth = -z.w - z.truncate().max(Vec3::ZERO).element_sum();
            (depth.max(0.).to_bits(), i.seed, i.flags)
        });
        let Some((words, tiles)) = bins(&data, view.viewport.zw(), ray, limit) else {
            continue;
        };
        let items: Vec<_> = data.into_iter().map(|(_, i)| i).collect();
        let tlas = ray.then(|| {
            let cube = cache.index.cube.get_or_insert_with(|| unit_box(dev, queue));
            stats.query_instances += count;
            tlas(dev, cube, cache.index.recycled.remove(&view_id), &items)
        });
        stats.index_bytes += words.len() * 4;
        stats.indexed_views += 1;
        stats.index_fallback_views -= 1;
        let index = ViewIndex {
            words: buffer(dev, bytemuck::cast_slice(&words)),
            tiles,
            tlas,
        };
        let instances = buffer(dev, bytemuck::cast_slice(&items));
        stats.instance_bytes += instances.size() as usize;
        stats.batches += 1;
        cache.draws.insert(
            view_id,
            vec![Batch {
                index: Some(index),
                cuts: None,
                decisions: None,
                parent: None,
                instances,
                field: arena.packed.clone(),
                count: count as u32,
                layout: Layout::Regular,
                occupied: 0,
                tile_capacity: 0,
                cluster_count: 0,
            }],
        );
    }
    batches.retain(|(view, _), _| !cache.draws.contains_key(view));
    stats.index_prepare_us = start.elapsed().as_micros() as u64;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(base: u32, rect: [f32; 4]) -> (u32, GpuInstance) {
        (
            base,
            GpuInstance {
                rect,
                ..GpuInstance::zeroed()
            },
        )
    }

    #[test]
    fn lists_cover_partial_edge_tiles_and_preserve_candidate_order() {
        // A single row. The last tile is just one pixel wide.
        let size = UVec2::new(33, 16);
        let items = [item(51, [-1., -1., 1., 1.]), item(11, [0.97, -1., 1., 1.])];
        let (words, n) = bins(&items, size, false, 64).unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            words,
            [3, 51, 11, 0, 12, 13, 1, 13, 14, 2, 14, 16, 0, 0, 0, 1]
        );
        assert!(bins(&items, size, false, 63).is_none());
        let (mask, n) = bins(&items, size, true, 48).unwrap();
        assert_eq!(n, 3);
        assert_eq!(mask, [3, 51, 11, 0, 12, 12, 1, 12, 12, 2, 12, 12]);
    }

    #[test]
    fn compact_masks_flip_ndc_y_and_skip_inactive_tiles() {
        let size = UVec2::splat(32);
        let items = [item(7, [0., -1., 1., 0.])];
        let (words, n) = bins(&items, size, false, 64).unwrap();
        assert_eq!(n, 1);
        assert_eq!(words, [2, 7, 0x10001, 5, 6, 0]);
        assert!(bins(&[], size, true, 64).is_none());
        assert!(bins(&items, UVec2::ZERO, false, 64).is_none());
        assert!(bins(&items, UVec2::splat(4096), false, 64).is_none());
    }
}
