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
    pub bins: Option<Buffer>,
    pub order_grid: Option<[u32; 2]>,
    pub tlas: Option<w::Tlas>,
}

#[derive(Default)]
pub(super) struct Storage {
    bins: HashMap<Entity, Buffer>,
    cube: Option<w::Blas>,
    recycled: HashMap<Entity, w::Tlas>,
}

impl Storage {
    pub(super) fn recycle(&mut self, draws: &mut HashMap<Entity, Vec<Batch>>) {
        self.recycled.clear();
        self.bins.clear();
        for (&view, batches) in draws.iter_mut() {
            if let Some(i) = batches.first_mut().and_then(|b| b.index.as_mut()) {
                if let Some(tlas) = i.tlas.take() {
                    self.recycled.insert(view, tlas);
                }
                if let Some(bins) = i.bins.take() {
                    self.bins.insert(view, bins);
                }
            }
        }
        draws.clear();
    }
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

// The query backend needs just an active-tile mask and field offsets.
fn ray_mask(items: &[(u32, GpuInstance)], size: UVec2, limit: usize) -> Option<(Vec<u32>, u32)> {
    let grid = UVec2::new(size.x.div_ceil(TILE), size.y.div_ceil(TILE));
    let n = grid.x as usize * grid.y as usize;
    if size.min_element() == 0 || grid.max_element() > 65535 || n > limit / 4 {
        return None;
    }
    let mut mask = vec![false; n];
    for (_, item) in items {
        for tile in tile_range(item.rect, size) {
            mask[tile] = true;
        }
    }
    let first = items.len() + 1;
    let active = mask.iter().filter(|&&b| b).count();
    if active == 0 || first + active > limit / 4 {
        return None;
    }
    let mut words = Vec::with_capacity(first + active);
    words.push(first as u32);
    words.extend(items.iter().map(|(base, _)| *base));
    for (tile, enabled) in mask.into_iter().enumerate() {
        if enabled {
            let x = tile as u32 % grid.x;
            let y = tile as u32 / grid.x;
            words.push(x | (y << 16));
        }
    }
    Some((words, active as u32))
}

// Auto uses lists only with many placements and substantial overlap.
// Explicit lists still work below that threshold. Order their inline IDs
// whenever overlap alone can amortize the extra dispatch.
pub(super) fn dense_lists(method: VoxletTraversal, count: usize, area: f32) -> bool {
    area >= 8.
        && (method == VoxletTraversal::TileLists
            || (method == VoxletTraversal::Auto && count >= 1024))
}

fn gpu_bins(
    dev: &w::Device,
    old: Option<Buffer>,
    size: UVec2,
    count: u32,
    limit: usize,
) -> Option<(Buffer, u32, [u32; 2])> {
    use voxlets_core::tiles::{INLINE, TILE, buffer_bytes};
    let grid = UVec2::new(size.x.div_ceil(TILE), size.y.div_ceil(TILE));
    let n = grid.x.checked_mul(grid.y)?;
    // Allow a smaller overflow pool at high resolutions. The flag and
    // inline buckets must always fit, even if there are no extra nodes.
    let bytes = buffer_bytes(size.x, size.y).min(limit as u64 & !7);
    if n == 0
        || grid.max_element() > dev.limits().max_compute_workgroups_per_dimension
        || 8 + u64::from(n) * (2 + INLINE) * 4 > bytes
        || count.div_ceil(64) > dev.limits().max_compute_workgroups_per_dimension
    {
        return None;
    }
    let bins = old.filter(|b| b.size() == bytes).unwrap_or_else(|| {
        dev.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets view tile lists"),
            size: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    Some((bins, n.max(count), grid.to_array()))
}

pub(super) fn prepare(
    cache: &mut Cache,
    batches: &mut HashMap<(Entity, Key), Vec<GpuInstance>>,
    views: &Views,
    stats: &mut VoxletStats,
    dev: &w::Device,
    queue: &w::Queue,
) {
    let indexed = |view: Entity, shadow| {
        cache.dense_lists.contains(&view)
            || matches!(
                cache.settings.for_view(shadow),
                VoxletTraversal::TileLists | VoxletTraversal::RayQuery
            )
    };
    if cache.method != VoxletExperiment::Off || !views.iter().any(|(v, _, s, _)| indexed(v, s)) {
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
    let Some(arena) = cache.arena.as_ref() else {
        stats.index_fallback_views = views
            .iter()
            .filter(|(v, _, s, _)| indexed(*v, *s) && batches.keys().any(|(id, _)| id == v))
            .count();
        cache.index = default();
        return;
    };
    for (view_id, view, shadow, _) in views {
        if !indexed(view_id, shadow) {
            continue;
        }
        let ray = cache.settings.for_view(shadow) == VoxletTraversal::RayQuery;
        let mut data = Vec::new();
        for (&(v, key), entries) in batches.iter() {
            if v == view_id {
                let base = (cache.buffers[&key].buffer.offset / 4) as u32;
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
        let (words, tiles, bins, order_grid) = if ray {
            let Some((words, tiles)) = ray_mask(&data, view.viewport.zw(), limit) else {
                continue;
            };
            (words, tiles, None, None)
        } else {
            let Some((bins, tiles, grid)) = gpu_bins(
                dev,
                cache.index.bins.remove(&view_id),
                view.viewport.zw(),
                count as u32,
                limit,
            ) else {
                continue;
            };
            stats.index_bytes += bins.size() as usize;
            // Dispatch likely occluders first. Atomics may still publish IDs
            // in any order, so only an accepted depth can reject another box.
            data.sort_by_cached_key(|(_, i)| std::cmp::Reverse(i.nearest.to_bits()));
            let words = std::iter::once(0)
                .chain(data.iter().map(|(base, _)| *base))
                .collect();
            let order_grid = cache.dense_lists.contains(&view_id).then_some(grid);
            (words, tiles, Some(bins), order_grid)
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
            bins,
            order_grid,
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
                field: arena.buffer.clone().into(),
                count: count as u32,
                layout: Layout::Regular,
                decoder: Codec(cache.settings.encoding, cache.settings.sparse_directory).decoder(),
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
    fn query_mask_covers_partial_tiles_once_and_flips_y() {
        let items = [item(51, [-1., -1., 1., 1.]), item(11, [0.97, -1., 1., 1.])];
        assert_eq!(
            ray_mask(&items, UVec2::new(33, 16), 24),
            Some((vec![3, 51, 11, 0, 1, 2], 3))
        );
        assert!(ray_mask(&items, UVec2::new(33, 16), 23).is_none());
        let items = [item(7, [0., -1., 1., 0.])];
        assert_eq!(
            ray_mask(&items, UVec2::splat(32), 64),
            Some((vec![2, 7, 0x10001], 1))
        );
        assert!(ray_mask(&[], UVec2::splat(32), 64).is_none());
        assert!(ray_mask(&items, UVec2::ZERO, 64).is_none());
        assert!(ray_mask(&items, UVec2::splat(4096), 64).is_none());
    }
    #[test]
    fn dense_list_ordering_respects_method_count_and_overlap() {
        use VoxletTraversal::{Auto, PerInstance, RayQuery, TileLists};
        assert!(!dense_lists(TileLists, 4096, 3.));
        assert!(dense_lists(TileLists, 40, 8.));
        assert!(!dense_lists(PerInstance, 4096, 12.));
        assert!(!dense_lists(RayQuery, 4096, 12.));
        assert!(!dense_lists(Auto, 16, 14.));
        assert!(!dense_lists(Auto, 100_000, 0.9));
        assert!(!dense_lists(Auto, 4096, 5.));
        assert!(dense_lists(Auto, 1024, 8.));
    }
}
