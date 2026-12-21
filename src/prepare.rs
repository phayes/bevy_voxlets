//! Extract shared immutable assets, select levels, then batch each view's instances.
use super::*;
use crate::experiment::Layout;
use bevy::{
    pbr::ShadowView,
    render::{
        Extract,
        renderer::RenderDevice,
        view::{ExtractedView, RetainedViewEntity},
    },
};
use bytemuck::{Pod, Zeroable};
use std::collections::{HashMap, HashSet};
use wgpu::{Buffer, BufferUsages, util::DeviceExt};

type Id = AssetId<VoxletAsset>;
type Key = (Id, usize);
type Choice = (RetainedViewEntity, Entity);
struct Placement {
    entity: Entity,
    id: Id,
    model: Mat4,
    inv: Mat4,
    old: Mat4,
    seed: u32,
    fade: u32,
    shadows: bool,
    error: f32,
    blend: bool,
}
#[derive(Resource, Default)]
pub(crate) struct Scene {
    frame: u32,
    settings: VoxletSettings,
    instances: Vec<Placement>,
    poses: HashMap<(Entity, Id), Mat4>,
    assets: HashMap<Id, VoxletAsset>,
    method: VoxletExperiment,
}
type Instances<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Voxlet,
        &'static GlobalTransform,
        &'static InheritedVisibility,
        Option<&'static NearFoliage>,
    ),
>;
pub(crate) fn extract(
    mut scene: ResMut<Scene>,
    items: Extract<Instances>,
    assets: Extract<Res<Assets<VoxletAsset>>>,
    settings: Extract<Res<VoxletSettings>>,
    method: Extract<Res<VoxletExperiment>>,
) {
    let last = std::mem::take(&mut scene.poses);
    scene.poses.reserve(last.len());
    scene.instances.clear();
    scene.assets.clear();
    scene.frame = scene.frame.wrapping_add(1);
    scene.settings = **settings;
    scene.method = **method;
    for (entity, vox, gt, vis, near) in &items {
        if !vis.get() {
            continue;
        }
        let Some(asset) = assets.get(&vox.asset) else {
            continue;
        };
        let model = gt.to_matrix();
        if !model.is_finite() || model.determinant() == 0. {
            continue;
        }
        // Keep last frame's matrix even when the near mesh owned every
        // sample. The first volume hits must inherit the parent velocity.
        let id = vox.asset.id();
        scene.poses.insert((entity, id), model);
        if near.is_some_and(|p| p.share == 0) {
            continue;
        }
        let inv = model.inverse();
        if !inv.is_finite() {
            continue;
        }
        scene.assets.entry(id).or_insert_with(|| asset.clone());
        let old = last.get(&(entity, id)).copied().unwrap_or(model);
        let seed = vox.instance_seed(entity);
        let fade = u32::from(near.map_or(u16::MAX, |p| p.share)) << 16;
        scene.instances.push(Placement {
            entity,
            id,
            model,
            inv,
            old,
            seed,
            fade,
            shadows: vox.cast_shadows,
            error: vox.pixel_error.max(0.01),
            blend: vox.blend_levels,
        });
    }
}
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct GpuInstance {
    model: [f32; 16],
    inv: [f32; 16],
    old: [f32; 16],
    rect: [f32; 4],
    lower: [f32; 3],
    edge: f32,
    dims: [u32; 3],
    flags: u32,
    seed: u32,
    phase: u32,
    material: [u32; 2],
}
pub(crate) struct Batch {
    pub instances: Buffer,
    pub field: Buffer,
    pub count: u32,
    pub layout: Layout,
    pub occupied: u32,
    pub tile_capacity: u64,
    pub cluster_count: u32,
}
struct Resident {
    asset: VoxletAsset,
    layout: Layout,
    buffer: Buffer,
    used: u32,
}
#[derive(Resource, Default)]
pub(crate) struct Cache {
    pub method: VoxletExperiment,
    pub draws: HashMap<Entity, Vec<Batch>>,
    buffers: HashMap<Key, Resident>,
    choices: HashMap<Choice, usize>,
}
/// Render-world counters. Field bytes exclude common Bevy targets and driver allocation overhead.
#[derive(Default, Resource, Debug, Clone, Copy)]
pub struct VoxletStats {
    pub instances: usize,
    pub assets: usize,
    pub resident_levels: usize,
    pub resident_bytes: usize,
    /// Bytes by which pinned coarse levels exceed the residency target.
    pub pinned_excess_bytes: usize,
    /// View-instance pairs dropped because no grid fits a GPU storage binding.
    pub missing_instances: usize,
    pub uploaded_bytes: usize,
    pub batches: usize,
    pub fallback_instances: usize,
    pub instance_bytes: usize,
    /// Finest level actually drawn across camera views. Zero is finest.
    pub camera_level: Option<usize>,
    /// Finest level actually drawn across shadow views.
    pub shadow_level: Option<usize>,
    /// Number of camera and light view-instance pairs drawing adjacent levels.
    pub blended_views: usize,
}

fn buffer(d: &wgpu::Device, data: &[u8]) -> Buffer {
    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Voxlets"),
        contents: data,
        usage: BufferUsages::STORAGE,
    })
}
/// Keep the coarsest grid within the screen-space error bound. Do not
/// repeatedly reverse the switch when a projected edge hovers at the limit.
fn select(
    edges: impl DoubleEndedIterator<Item = f32> + ExactSizeIterator,
    scale: f32,
    error: f32,
    old: Option<usize>,
) -> usize {
    edges
        .enumerate()
        .rev()
        .find_map(|(i, h)| {
            let margin = match old {
                Some(o) if i <= o => 1.1,
                Some(_) => 0.9,
                None => 1.,
            };
            (h * scale <= error * margin).then_some(i)
        })
        .unwrap_or(0)
}
fn bounds(clip: Mat4, g: Grid, size: Vec2) -> Option<[f32; 4]> {
    let lo = g.lower;
    let hi = g.upper();
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    let mut behind = true;
    let mut outside = true;
    let mut crosses = false;
    for z in [lo.z, hi.z] {
        for y in [lo.y, hi.y] {
            for x in [lo.x, hi.x] {
                let p = clip * Vec4::new(x, y, z, 1.);
                behind &= p.z > p.w;
                outside &= p.z < 0.;
                if p.w <= 0. {
                    crosses = true;
                    continue;
                }
                let xy = p.truncate().truncate() / p.w;
                min = min.min(xy);
                max = max.max(xy);
            }
        }
    }
    if behind || outside {
        return None;
    }
    if crosses {
        return Some([-1., -1., 1., 1.]);
    }
    let pad = Vec2::splat(4.) / size;
    min = (min - pad).max(Vec2::NEG_ONE);
    max = (max + pad).min(Vec2::ONE);
    min.cmplt(max).all().then_some([min.x, min.y, max.x, max.y])
}

// Blend ±20% around a transition. Meet neighbouring bands at their
// geometric midpoint for irregularly spaced grids. Never need three levels.
fn blend(count: usize, edge: impl Fn(usize) -> f32, scale: f32, error: f32) -> (usize, u32) {
    for coarse in (1..count).rev() {
        let ratio = edge(coarse) * scale / error;
        let lo = if coarse + 1 == count {
            0.8
        } else {
            0.8_f32.max((edge(coarse) / edge(coarse + 1)).sqrt())
        };
        let hi = 1.2_f32.min((edge(coarse) / edge(coarse - 1)).sqrt());
        if ratio <= lo {
            return (coarse, 0);
        }
        if ratio < hi {
            let t = (hi - ratio) / (hi - lo);
            let cut = (16384. * t * t * (3. - 2. * t)).round() as u32;
            if cut >= 16384 {
                return (coarse, 0);
            }
            return (coarse - 1, cut);
        }
    }
    (0, 0)
}

struct Request {
    index: usize,
    view: Entity,
    requested: usize,
    cut: u32,
    shadow: bool,
    clip: Mat4,
    size: Vec2,
}
type Views<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static ExtractedView, Has<ShadowView>),
    Or<(With<Camera3d>, With<ShadowView>)>,
>;

pub(crate) fn prepare(
    scene: Res<Scene>,
    frame: Res<bevy::diagnostic::FrameCount>,
    mut cache: ResMut<Cache>,
    mut stats: ResMut<VoxletStats>,
    device: Res<RenderDevice>,
    views: Views,
) {
    let dev = device.wgpu_device();
    let cache = &mut *cache;
    cache.draws.clear();
    cache.method = scene.method;
    // An asset can be replaced under the same handle by hot reload.
    cache.buffers.retain(|(id, _), b| {
        scene.assets.get(id).is_some_and(|a| {
            Arc::ptr_eq(&b.asset.0, &a.0)
                && b.layout == scene.method.layout(a)
                && match (&b.asset.1, &a.1) {
                    (Some(old), Some(new)) => Arc::ptr_eq(old, new),
                    (None, None) => true,
                    _ => false,
                }
        })
    });
    let old = std::mem::take(&mut cache.choices);
    *stats = VoxletStats {
        instances: scene.instances.len(),
        assets: scene.assets.len(),
        ..default()
    };
    let mut requests = Vec::new();
    let mut pins = HashSet::new();
    let mut wanted = HashSet::new();
    for (view_id, view, shadow) in &views {
        let size = Vec2::new(view.viewport.z as f32, view.viewport.w as f32);
        if size.min_element() <= 0. {
            continue;
        }
        let vp = view
            .clip_from_world
            .unwrap_or_else(|| view.clip_from_view * view.world_from_view.to_matrix().inverse());
        for (index, item) in scene.instances.iter().enumerate() {
            if shadow && !item.shadows {
                continue;
            }
            let clip = vp * item.model;
            let levels = scene.assets[&item.id].data().levels();
            let grid = levels[0].grid();
            let centre = (grid.lower + grid.upper()) * 0.5;
            let scale = pixel_scale(clip, size, (clip * centre.extend(1.)).w);
            let choice = (view.retained_view_entity, item.entity);
            let (requested, cut) = if item.blend {
                blend(levels.len(), |i| levels[i].grid().edge, scale, item.error)
            } else {
                (
                    select(
                        levels.iter().map(|l| l.grid().edge),
                        scale,
                        item.error,
                        old.get(&choice).copied(),
                    ),
                    0,
                )
            };
            if bounds(clip, levels[requested].grid(), size).is_none() {
                continue;
            }
            cache.choices.insert(choice, requested);
            pins.insert((item.id, levels.len() - 1));
            wanted.insert((item.id, requested));
            if cut > 0 {
                wanted.insert((item.id, requested + 1));
            }
            requests.push(Request {
                index,
                view: view_id,
                requested,
                cut,
                shadow,
                clip,
                size,
            });
        }
    }
    // Coarse fallbacks are mandatory. Admit refinement by increasing cost,
    // evicting unused refinements before oversubscribing the field budget.
    let mut order: Vec<_> = wanted.difference(&pins).copied().collect();
    let cost = |(id, k): Key| {
        let asset = &scene.assets[&id];
        asset.bytes(k, scene.method.layout(asset))
    };
    order.sort_by_key(|&key| (cost(key), key));
    let limit = dev.limits().max_storage_buffer_binding_size as usize;
    let capacity = scene.settings.resident_bytes;
    let mut reserved = pins
        .iter()
        .copied()
        .filter(|&k| cost(k) <= limit)
        .map(cost)
        .sum::<usize>();
    stats.pinned_excess_bytes = reserved.saturating_sub(capacity);
    // Reserve the active coarse grids before any refinement. This also
    // handles a budget reduction while all requests are already resident.
    let mut admitted = Vec::new();
    for key in pins.iter().copied().chain(order) {
        let n = cost(key);
        if n > limit {
            continue;
        }
        let coarse = pins.contains(&key);
        let upload = scene.settings.upload_bytes_per_frame;
        if !coarse
            && (reserved + n > capacity
                || (!cache.buffers.contains_key(&key)
                    && (upload == 0
                        || (stats.uploaded_bytes != 0 && stats.uploaded_bytes + n > upload))))
        {
            continue;
        }
        if !coarse {
            reserved += n;
        }
        if !cache.buffers.contains_key(&key) {
            stats.uploaded_bytes += n;
        }
        admitted.push(key);
    }
    let used: HashSet<_> = admitted.iter().copied().collect();
    let mut cold: Vec<_> = cache
        .buffers
        .iter()
        .filter(|(k, _)| !used.contains(k))
        .map(|(&key, b)| (scene.frame.wrapping_sub(b.used), key))
        .collect();
    cold.sort_unstable();
    for (age, key) in cold {
        let n = cost(key);
        if age >= 120 || reserved + n > capacity {
            cache.buffers.remove(&key);
        } else {
            reserved += n;
        }
    }
    for key in admitted {
        cache
            .buffers
            .entry(key)
            .or_insert_with(|| {
                let asset = scene.assets[&key.0].clone();
                let layout = scene.method.layout(&asset);
                let gpu = buffer(dev, bytemuck::cast_slice(&asset.gpu_words(key.1, layout)));
                Resident {
                    asset,
                    layout,
                    buffer: gpu,
                    used: scene.frame,
                }
            })
            .used = scene.frame;
    }
    let mut batches = HashMap::<(Entity, Key), Vec<GpuInstance>>::new();
    for r in requests {
        let item = &scene.instances[r.index];
        let levels = scene.assets[&item.id].data().levels();
        let Some(k) =
            (r.requested..levels.len()).find(|k| cache.buffers.contains_key(&(item.id, *k)))
        else {
            stats.missing_instances += 1;
            continue;
        };
        // Never dither a missing partner. A delayed upload or an eviction
        // promotes the available level to full coverage immediately.
        let dual = r.cut != 0 && k == r.requested && cache.buffers.contains_key(&(item.id, k + 1));
        if k != r.requested || (r.cut != 0 && !dual) {
            stats.fallback_instances += 1;
        }
        stats.blended_views += usize::from(dual);
        for coarse in 0..=usize::from(dual) {
            let k = k + coarse;
            let l = &levels[k];
            let mix = if dual {
                (r.cut << 1) | ((coarse as u32) << 15)
            } else {
                0
            };
            let g = l.grid();
            let Some(rect) = bounds(r.clip, g, r.size) else {
                continue;
            };
            let level = if r.shadow {
                &mut stats.shadow_level
            } else {
                &mut stats.camera_level
            };
            *level = Some(level.map_or(k, |old| old.min(k)));
            batches
                .entry((r.view, (item.id, k)))
                .or_default()
                .push(GpuInstance {
                    model: item.model.to_cols_array(),
                    inv: item.inv.to_cols_array(),
                    old: item.old.to_cols_array(),
                    rect,
                    lower: g.lower.to_array(),
                    edge: g.edge,
                    dims: g.dims.to_array(),
                    flags: item.fade | mix | l.fit() as u32,
                    seed: item.seed,
                    phase: if scene.settings.temporal_sampling {
                        frame.0
                    } else {
                        0
                    },
                    // Keep both words in the instance. The Metal check caught
                    // corrupt emission with literal middle G-buffer channels.
                    // RGB9E5 emission, then reflectance, metallic, occlusion and clearcoat.
                    material: [0, 0x00ff004d],
                });
        }
    }
    for ((view, key), items) in batches {
        let resident = &cache.buffers[&key];
        let occupied = resident.asset.data().levels()[key.1].occupied() as u32;
        if occupied == 0 && resident.layout == Layout::Splat {
            continue;
        }
        let max = dev.limits().max_storage_buffer_binding_size as usize / size_of::<GpuInstance>();
        for group in items.chunks(max) {
            let instances = buffer(dev, bytemuck::cast_slice(group));
            stats.instance_bytes += instances.size() as usize;
            let field = resident.buffer.clone();
            let tile_capacity = if cache.method == VoxletExperiment::Tiles {
                let size = views.get(view).unwrap().1.viewport.zw().as_vec2();
                group
                    .iter()
                    .map(|g| {
                        let [x, y, u, v] = g.rect;
                        // Two boundary tiles per axis cover rounding and origin.
                        let n = ((Vec2::new(u - x, v - y) * size / 16.).ceil().as_uvec2() + 2)
                            .as_u64vec2();
                        n.x * n.y
                    })
                    .sum()
            } else {
                0
            };
            cache.draws.entry(view).or_default().push(Batch {
                instances,
                field,
                count: group.len() as u32,
                layout: resident.layout,
                occupied,
                tile_capacity,
                cluster_count: if matches!(resident.layout, Layout::Clusters(_)) {
                    resident.asset.1.as_ref().unwrap().layer(key.1).1.len() as u32
                } else {
                    0
                },
            });
            stats.batches += 1;
        }
    }
    stats.resident_bytes = reserved;
    stats.resident_levels = cache.buffers.len();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adjacent_levels_have_continuous_coverage() {
        let edges = [0.25, 0.5, 1.];
        let choose = |scale| blend(3, |i| edges[i], scale, 1.);
        assert_eq!(choose(0.8), (2, 0));
        assert_eq!(choose(1.), (1, 8192));
        assert_eq!(choose(1.2), (1, 0));
        assert_eq!(choose(2.), (0, 8192));
        assert_eq!(choose(2.4), (0, 0));
        for edges in [[0.25, 0.5, 1.], [1., 1.04, 1.09]] {
            let mut last = 2.;
            for step in 1..=5000 {
                let (level, cut) = blend(3, |i| edges[i], step as f32 / 1000., 1.);
                let weight = level as f32 + cut as f32 / 16384.;
                assert!(weight <= last && last - weight < 0.05);
                last = weight;
            }
        }
    }

    #[test]
    fn hysteresis() {
        let level = |scale, old| select([0.25, 0.5, 1.].into_iter(), scale, 1., old);
        assert_eq!(level(1., None), 2);
        assert_eq!(level(1.05, Some(2)), 2);
        assert_eq!(level(1.12, Some(2)), 1);
        assert_eq!(level(0.95, Some(1)), 1);
        assert_eq!(level(0.89, Some(1)), 2);
        assert_eq!(level(5., Some(2)), 0);
    }
}
