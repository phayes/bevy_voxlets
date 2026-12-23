//! Shared scene candidates. Keep the regular batches as the fallback for
//! unsupported devices, oversized views and views that opt out.
use super::*;
use std::time::Instant;
use wgpu as w;

const TILE: u32 = 16;
const SCRATCH_LIMIT: usize = 64 * 1024 * 1024;
const AUTO_MIN_INSTANCES: usize = 1024;
pub(crate) struct Bins {
    pub buffer: Buffer,
    pub clear_bytes: u64,
}

pub(crate) struct ViewIndex {
    pub words: Buffer,
    pub masks: Option<[u32; 2]>,
    pub visibility: Option<w::TextureView>,
    pub tiles: u32,
    pub bins: Option<Bins>,
    pub order_grid: Option<[u32; 2]>,
    pub tlas: Option<w::Tlas>,
}

#[derive(Default)]
pub(super) struct Storage {
    bins: HashMap<Entity, Buffer>,
    visibility: HashMap<Entity, w::TextureView>,
    cube: Option<w::Blas>,
    recycled: HashMap<Entity, w::Tlas>,
}

impl Storage {
    pub(super) fn recycle(&mut self, draws: &mut HashMap<Entity, Vec<Batch>>) {
        self.recycled.clear();
        self.bins.clear();
        self.visibility.clear();
        for (&view, batches) in draws.iter_mut() {
            if let Some(i) = batches.first_mut().and_then(|b| b.index.as_mut()) {
                if let Some(target) = i.visibility.take() {
                    self.visibility.insert(view, target);
                }
                if let Some(tlas) = i.tlas.take() {
                    self.recycled.insert(view, tlas);
                }
                if let Some(bins) = i.bins.take() {
                    self.bins.insert(view, bins.buffer);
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
                // wgpu-core 31 rebuilds even in PreferUpdate mode. Reuse the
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
            0,
            w::AccelerationStructureInstanceFlags::empty(),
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
            || (method == VoxletTraversal::Auto && count >= AUTO_MIN_INSTANCES))
}

fn gpu_bins(
    dev: &w::Device,
    old: Option<Buffer>,
    size: UVec2,
    count: u32,
    shadow: bool,
) -> Option<(Bins, u32, [u32; 2])> {
    use voxlets_core::tiles::{self, TILE};
    let grid = UVec2::new(size.x.div_ceil(TILE), size.y.div_ceil(TILE));
    let n = grid.x.checked_mul(grid.y)?;
    let limits = dev.limits();
    let limit = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    let allocation = if shadow {
        tiles::shadow(size.x, size.y, limit.min(SCRATCH_LIMIT as u64))?
    } else {
        tiles::Layout::Linked.camera(size.x, size.y, limit)?
    };
    if grid.max_element() > limits.max_compute_workgroups_per_dimension
        || count.div_ceil(64) > limits.max_compute_workgroups_per_dimension
    {
        return None;
    }
    let bytes = allocation.bytes;
    let bins = old.filter(|b| b.size() == bytes).unwrap_or_else(|| {
        dev.create_buffer(&w::BufferDescriptor {
            label: Some("Voxlets view tile lists"),
            size: bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let bins = Bins {
        buffer: bins,
        clear_bytes: allocation.clear_bytes,
    };
    Some((bins, n.max(count), grid.to_array()))
}

// A group handles one instance, including its eight output words. The
// final dispatch row may be partial. Check before extending the offset table.
fn mask_grid(count: u32, max_groups: u32, limit: usize) -> Option<[u32; 2]> {
    if count == 0 || max_groups == 0 || 4 + u64::from(count) * 36 > limit as u64 {
        return None;
    }
    let y = count.div_ceil(max_groups);
    (y <= max_groups).then(|| [count.div_ceil(y), y])
}

// An ordered list already passed the projected overlap test. Explicit
// lists can be ordered for just a few large objects, where a full-screen
// resolve and an extra attachment are unlikely to pay for themselves.
fn split_camera(
    passes: Option<VoxletPassExperiment>,
    ordered: bool,
    count: usize,
    viewport: UVec2,
    target: UVec2,
) -> bool {
    passes.map_or_else(
        || ordered && count >= AUTO_MIN_INSTANCES && viewport == target,
        |p| p.split_visibility,
    )
}

// Estimate the cost once per resident batch. The mask dispatch scans
// every brick header, including empty ones. Thin fields (e.g. gratings)
// can cover the entire mask while requiring a very short ray walk.
#[derive(Default)]
struct MaskWork {
    headers: u64,
    volume_entries: usize,
}

impl MaskWork {
    fn add(&mut self, dims: UVec3, count: usize) {
        self.headers += u64::from(dims.element_product() / 64) * count as u64;
        if dims.min_element() >= 16 {
            self.volume_entries += count;
        }
    }

    fn worthwhile(&self, count: usize, size: UVec2) -> bool {
        // Require a majority with at least one cell per mask bin on
        // every axis. Bound the scan even in extreme depth complexity.
        self.volume_entries > count / 2
            && self.headers <= 16 * u64::from(size.x) * u64::from(size.y)
    }
}

fn fits_visibility(size: UVec2) -> bool {
    size.min_element() > 0 && u64::from(size.x) * u64::from(size.y) <= SCRATCH_LIMIT as u64 / 8
}

fn visibility_target(
    dev: &w::Device,
    old: Option<w::TextureView>,
    size: UVec2,
) -> Option<w::TextureView> {
    // Match the live depth attachment, including custom viewport origins.
    if !fits_visibility(size) {
        return None;
    }
    let size = w::Extent3d {
        width: size.x,
        height: size.y,
        depth_or_array_layers: 1,
    };
    Some(
        old.filter(|v| v.texture().size() == size)
            .unwrap_or_else(|| {
                dev.create_texture(&w::TextureDescriptor {
                    label: Some("Voxlets visibility"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: w::TextureDimension::D2,
                    format: w::TextureFormat::Rg32Uint,
                    usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
                .create_view(&default())
            }),
    )
}

// All fields in an indexed view must work with the same pipeline.
fn shared_decoder(range: Option<(usize, usize)>) -> Option<usize> {
    range
        .filter(|&(lo, hi)| lo != 0 || hi == 0)
        .map(|(_, hi)| hi)
}

pub(super) fn prepare(
    cache: &mut Cache,
    batches: &mut HashMap<(Entity, Key), Vec<GpuInstance>>,
    views: &Views,
    (passes, cameras): (Option<VoxletPassExperiment>, &Query<&ExtractedCamera>),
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
    if !views.iter().any(|(v, _, s, _)| indexed(v, s)) {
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
        let camera_list = !ray && !shadow;
        let mut data = Vec::new();
        let mut mask_work = MaskWork::default();
        // Streamed layouts come from the files. Packed decoders can share flat packed
        // fields, but original records need a separate decoder.
        let mut decoders = None;
        for (&(v, key), entries) in batches.iter() {
            if v == view_id {
                let d = cache.buffers[&key].codec.decoder();
                let (lo, hi) = decoders.unwrap_or((d, d));
                decoders = Some((lo.min(d), hi.max(d)));
                if camera_list && let Some(item) = entries.first() {
                    mask_work.add(UVec3::from_array(item.dims), entries.len());
                }
                let base = (cache.buffers[&key].buffer.offset / 4) as u32;
                data.extend(entries.iter().map(|i| (base, *i)));
            }
        }
        let count = data.len();
        if count == 0 {
            continue;
        }
        stats.index_fallback_views += 1;
        let Some(decoder) = shared_decoder(decoders) else {
            continue;
        };
        if (ray && !supported)
            || count * size_of::<GpuInstance>() > limit
            || (ray && count > limits.max_tlas_instance_count.min(1 << 24) as usize)
        {
            continue;
        }
        let (mut words, tiles, bins, order_grid) = if ray {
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
                shadow,
            ) else {
                continue;
            };
            stats.index_bytes += bins.buffer.size() as usize;
            // Dispatch likely occluders first. Atomics may still publish IDs
            // in any order, so only an accepted depth can reject another box.
            data.sort_by_cached_key(|(_, i)| std::cmp::Reverse(i.nearest.to_bits()));
            let words: Vec<u32> = std::iter::once(0)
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
        let visibility = if camera_list {
            cameras
                .get(view_id)
                .ok()
                .and_then(|c| c.physical_target_size)
                .filter(|&size| {
                    split_camera(
                        passes,
                        order_grid.is_some(),
                        count,
                        view.viewport.zw(),
                        size,
                    )
                })
                .and_then(|size| {
                    visibility_target(dev, cache.index.visibility.remove(&view_id), size)
                })
        } else {
            None
        };
        if let Some(v) = &visibility {
            let size = v.texture().size();
            stats.visibility_bytes += size.width as usize * size.height as usize * 8;
        }
        let masked = !ray
            && passes.map_or_else(
                || visibility.is_some() && mask_work.worthwhile(count, view.viewport.zw()),
                |p| {
                    if shadow {
                        p.shadow_masks
                    } else {
                        p.camera_masks
                    }
                },
            );
        let masks = masked
            .then(|| {
                mask_grid(
                    count as u32,
                    limits.max_compute_workgroups_per_dimension,
                    limit,
                )
            })
            .flatten();
        if masks.is_some() {
            words.resize(words.len() + count * 8, 0);
            if shadow {
                stats.shadow_mask_bytes += count * 32;
            } else {
                stats.camera_mask_bytes += count * 32;
            }
        }
        let forced_split = camera_list && passes.is_some_and(|p| p.split_visibility);
        stats.pass_fallback_views += usize::from(
            (passes.is_some() && masked && masks.is_none())
                || (forced_split && visibility.is_none()),
        );
        stats.index_bytes += words.len() * 4;
        stats.indexed_views += 1;
        stats.index_fallback_views -= 1;
        let index = ViewIndex {
            words: buffer(dev, bytemuck::cast_slice(&words)),
            masks,
            visibility,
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
                decoder,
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
    fn indexed_views_never_mix_original_and_packed_records() {
        assert_eq!(shared_decoder(Some((0, 0))), Some(0));
        assert_eq!(shared_decoder(Some((1, 2))), Some(2));
        assert_eq!(shared_decoder(Some((0, 2))), None);
        assert_eq!(shared_decoder(None), None);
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
    fn split_visibility_requires_a_dense_full_camera_unless_overridden() {
        let size = UVec2::new(1920, 1080);
        assert!(split_camera(None, true, 1024, size, size));
        assert!(!split_camera(None, true, 1023, size, size));
        assert!(!split_camera(None, false, 4096, size, size));
        assert!(!split_camera(None, true, 4096, size / 2, size));
        let mut forced = VoxletPassExperiment::default();
        assert!(!split_camera(Some(forced), true, 4096, size, size));
        forced.split_visibility = true;
        assert!(split_camera(Some(forced), false, 1, size / 2, size));
        assert!(fits_visibility(UVec2::new(3840, 2160)));
        assert!(fits_visibility(UVec2::new(4096, 2048)));
        assert!(!fits_visibility(UVec2::new(4096, 2049)));
        assert!(!fits_visibility(UVec2::splat(u32::MAX)));
        assert!(!fits_visibility(UVec2::ZERO));
    }

    #[test]
    fn automatic_masks_account_for_grid_depth_and_total_header_scan() {
        let size = UVec2::new(1920, 1080);
        let mut work = MaskWork::default();
        work.add(UVec3::new(64, 64, 8), 1024);
        assert!(!work.worthwhile(1024, size));
        work.add(UVec3::new(28, 28, 20), 1024);
        assert!(!work.worthwhile(2048, size));
        work.add(UVec3::new(28, 28, 20), 1);
        assert!(work.worthwhile(2049, size));
        let mut work = MaskWork::default();
        work.add(UVec3::splat(64), 1024);
        assert!(work.worthwhile(1024, UVec2::splat(512)));
        assert!(!work.worthwhile(1024, UVec2::new(511, 512)));
    }

    #[test]
    fn projected_masks_include_offsets_and_fit_both_dispatch_axes() {
        assert_eq!(mask_grid(17, 16, 616), Some([9, 2]));
        assert_eq!(mask_grid(17, 16, 615), None);
        assert_eq!(mask_grid(256, 16, 10000), Some([16, 16]));
        assert_eq!(mask_grid(257, 16, 10000), None);
        assert_eq!(mask_grid(0, 16, 10000), None);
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
