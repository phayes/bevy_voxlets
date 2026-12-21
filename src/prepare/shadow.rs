//! Static voxel-only shadow layers. Compare actual resident casters so a
//! late upload, a changed fade or a hot reload cannot reuse stale depth.
use super::*;
use std::sync::{
    Weak,
    atomic::{AtomicBool, Ordering},
};
use wgpu as w;

const LIMIT: usize = 64 << 20;

#[derive(PartialEq)]
struct Projection {
    pose: Mat4,
    clip: Mat4,
    override_clip: Option<Mat4>,
    size: UVec2,
    codec: Codec,
    traversal: VoxletTraversal,
}

#[derive(PartialEq)]
struct Caster {
    model: [f32; 16],
    flags: u32,
    seed: u32,
}

struct Group {
    // A weak reference distinguishes reloads even under the same handle.
    data: Weak<Voxels>,
    casters: Vec<Caster>,
}

struct History {
    projection: Projection,
    groups: HashMap<Key, Group>,
    layer: Option<Layer>,
}

pub(crate) struct Layer {
    pub depth: w::TextureView,
    pub scissor: [u32; 4],
    ready: AtomicBool,
}
impl Layer {
    pub fn recorded(&self) {
        self.ready.store(true, Ordering::Release);
    }
    fn new(d: &w::Device, size: UVec2, rect: Vec4) -> Self {
        let texture = d.create_texture(&w::TextureDescriptor {
            label: Some("Voxlets static shadow layer"),
            size: w::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Depth32Float,
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        // Limit composition to the union of projected casters. This matters
        // for a small asset in a large directional cascade.
        let lo = ((Vec2::new(rect.x, -rect.w) + 1.) * 0.5 * size.as_vec2())
            .floor()
            .as_uvec2();
        let hi = ((Vec2::new(rect.z, -rect.y) + 1.) * 0.5 * size.as_vec2())
            .ceil()
            .as_uvec2()
            .min(size);
        Self {
            scissor: [lo.x, lo.y, hi.x - lo.x, hi.y - lo.y],
            depth: texture.create_view(&default()),
            ready: AtomicBool::new(false),
        }
    }
}

#[derive(Default)]
pub(crate) struct Shadows(HashMap<RetainedViewEntity, History>);
impl Shadows {
    pub fn get(&self, view: &ExtractedView) -> Option<&Layer> {
        self.0.get(&view.retained_view_entity)?.layer.as_ref()
    }

    pub(super) fn prepare(
        &mut self,
        scene: &Scene,
        views: &Views,
        batches: &mut HashMap<(Entity, Key), Vec<GpuInstance>>,
        stats: &mut VoxletStats,
        dev: &w::Device,
    ) {
        let mut old = std::mem::take(&mut self.0);
        // Research passes and cuts can change per-region data independently.
        if scene.method != VoxletExperiment::Off
            || scene.settings.shadow_cache == ShadowCache::Off
            || scene.settings.shadow_traversal == VoxletTraversal::Cuts
        {
            return;
        }
        let mut available = LIMIT;
        for (id, v, shadow, jitter) in views {
            if !shadow || jitter || v.viewport.xy() != UVec2::ZERO {
                continue;
            }
            let size = v.viewport.zw();
            let bytes = 4 * size.x as usize * size.y as usize;
            if bytes == 0 || bytes > available {
                continue;
            }
            let projection = Projection {
                pose: v.world_from_view.to_matrix(),
                clip: v.clip_from_view,
                override_clip: v.clip_from_world,
                size,
                codec: Codec(scene.settings.encoding, scene.settings.sparse_directory),
                traversal: scene.settings.shadow_traversal,
            };
            let mut previous = old.remove(&v.retained_view_entity);
            let mut unchanged = previous
                .as_ref()
                .is_some_and(|p| p.projection == projection);
            let mut groups = HashMap::new();
            let mut rect = Vec4::new(1., 1., -1., -1.);
            for (&(view, key), items) in batches.iter() {
                if id != view {
                    continue;
                }
                let data = Arc::downgrade(&scene.assets[&key.0].0);
                let group = previous.as_mut().and_then(|p| p.groups.remove(&key));
                unchanged &= group
                    .as_ref()
                    .is_some_and(|g| g.data.ptr_eq(&data) && g.casters.len() == items.len());
                let mut casters = group.map_or_else(Vec::new, |g| g.casters);
                for (i, item) in items.iter().enumerate() {
                    let [x, y, z, w] = item.rect;
                    rect = Vec4::new(rect.x.min(x), rect.y.min(y), rect.z.max(z), rect.w.max(w));
                    let caster = Caster {
                        model: item.model,
                        flags: item.flags,
                        seed: item.seed,
                    };
                    if let Some(last) = casters.get_mut(i) {
                        unchanged &= *last == caster;
                        *last = caster;
                    } else {
                        casters.push(caster);
                    }
                }
                casters.truncate(items.len());
                groups.insert(key, Group { data, casters });
            }
            if groups.is_empty() {
                continue;
            }
            unchanged &= previous.as_ref().is_some_and(|p| p.groups.is_empty());
            let layer = if unchanged {
                available -= bytes;
                stats.shadow_cache_bytes += bytes;
                let layer = previous
                    .and_then(|p| p.layer)
                    .unwrap_or_else(|| Layer::new(dev, size, rect));
                if layer.ready.load(Ordering::Acquire) {
                    // This view only needs composition, with no caster uploads or traversal.
                    batches.retain(|(view, _), _| *view != id);
                    stats.cached_shadow_views += 1;
                }
                Some(layer)
            } else {
                None
            };
            self.0.insert(
                v.retained_view_entity,
                History {
                    projection,
                    groups,
                    layer,
                },
            );
        }
    }
}
