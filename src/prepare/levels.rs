//! Choose how much detail each camera or shadow view needs for each visible
//! object. Several views can share the same voxel field on the GPU.
use super::*;

/// The detail one view would use for a placement if all levels were ready.
pub(super) struct Request<'a> {
    pub item: &'a Placement,
    pub asset: &'a VoxletAsset,
    pub view: Entity,
    /// Stable view ID for tracking changes across frames.
    pub retained: RetainedViewEntity,
    /// Preferred level of detail. Level 0 is the finest.
    pub requested: usize,
    /// Frame number for sampling patterns that change over time, otherwise zero.
    pub phase: u32,
    /// Offset that keeps the sampling pattern aligned with the object.
    pub shift: u32,
    /// Fraction of pixels assigned to the next coarser level, in units of
    /// 1/16384. Zero uses only the requested level.
    pub cut: u32,
    pub shadow: bool,
    /// Transform from the object's local coordinates to clip space.
    pub clip: Mat4,
    /// Viewport dimensions in pixels.
    pub size: Vec2,
}

/// This frame's requests and the fields they can share across views.
#[derive(Default)]
pub(super) struct Demand<'a> {
    pub requests: Vec<Request<'a>>,
    /// Pin each visible asset's coarsest level as a fallback. The GPU skips
    /// a pinned level only if it's too large for a shader to bind.
    pub pins: HashSet<Key>,
    /// Levels needed for drawing, including both levels during a blend.
    pub wanted: HashSet<Key>,
    /// Next coarser levels (parents) that can replace parts of a finer field.
    pub parents: HashSet<Key>,
    /// Levels that need a table to choose detail for each region.
    pub cut_fields: HashSet<Key>,
}

impl<'a> Demand<'a> {
    /// Choose detail separately for each view. Remember each choice to reduce
    /// flicker when small changes in distance would switch levels repeatedly.
    pub fn collect(
        frame: &Frame<'a, '_, '_>,
        phase: u32,
        cache: &mut Cache,
        stats: &mut VoxletStats,
    ) -> Self {
        let scene = frame.scene;
        let old = std::mem::take(&mut cache.choices);
        let mut demand = Self::default();
        for (view_id, view, shadow, jitter, resolution) in frame.views {
            let viewport = view.main_pass_viewport(resolution);
            let size = viewport.zw().as_vec2();
            if size.min_element() <= 0. {
                continue;
            }
            let traversal = scene.settings.for_view(shadow);
            let first = demand.requests.len();
            let mut area = 0.;
            let (phase, anchored) = sample_mode(scene.settings, shadow, jitter, phase);
            let bias = scene.settings.lod_scale(shadow);
            let vp = view.clip_from_world.unwrap_or_else(|| {
                view.clip_from_view * view.world_from_view.to_matrix().inverse()
            });
            for item in &scene.instances {
                if (shadow && !item.shadows) || (!shadow && frame.far_mesh_covers(item.entity)) {
                    continue;
                }

                // Estimate how many pixels a voxel spans at the grid's centre.
                let clip = vp * item.model;
                let asset = &scene.assets[&item.id];
                let mips = asset.mips();
                let grid = asset.grid(0);
                let centre = (grid.lower + grid.upper()) * 0.5;
                let scale = pixel_scale(clip, size, (clip * centre.extend(1.)).w) * bias;
                let choice = (view.retained_view_entity, item.entity);
                let (requested, cut) = if item.blend {
                    blend(mips, |i| asset.grid(i).edge, scale, item.error)
                } else {
                    let edges = (0..mips).map(|k| asset.grid(k).edge);
                    let last = old.get(&choice).copied();
                    (select(edges, scale, item.error, last), 0)
                };
                let Some(Proxy {
                    rect: [x, y, z, w], ..
                }) = bounds(clip, asset.grid(requested), size)
                else {
                    continue;
                };
                area += (z - x) * (w - y) * 0.25;
                cache.choices.insert(choice, requested);

                let regional = traversal == VoxletTraversal::Cuts && frame.tolerance > 0.;
                demand.want(item.id, mips, requested, cut > 0, regional);
                demand.requests.push(Request {
                    item,
                    asset,
                    view: view_id,
                    retained: view.retained_view_entity,
                    requested,
                    phase,
                    shift: if anchored {
                        pixel_shift(clip, grid, viewport)
                    } else {
                        0
                    },
                    cut,
                    shadow,
                    clip,
                    size,
                });
            }
            stats.max_projected_layers = stats.max_projected_layers.max(area);
            if index::dense_lists(traversal, demand.requests.len() - first, area) {
                cache.dense_lists.insert(view_id);
            }
        }
        demand
    }

    /// Always request a fallback. Dithering splits pixels between two levels,
    /// and regional selection lets parts of either level use its parent.
    fn want(&mut self, id: Id, mips: usize, requested: usize, dither: bool, regional: bool) {
        self.pins.insert((id, mips - 1));
        let drawn = requested..=requested + usize::from(dither);
        self.wanted.extend(drawn.clone().map(|k| (id, k)));
        if regional {
            for k in drawn.filter(|k| k + 1 < mips) {
                self.cut_fields.insert((id, k));
                self.parents.insert((id, k + 1));
            }
        }
    }

    /// Try unpinned levels needed for drawing before optional parents. Within
    /// each group, try the fields that use the least GPU memory first.
    pub fn refinements(&self, frame: &Frame) -> Vec<Key> {
        let mut order: Vec<_> = self.wanted.difference(&self.pins).copied().collect();
        order.sort_by_key(|&key| (frame.cost(key), key));
        let mut extra: Vec<_> = self
            .parents
            .difference(&self.wanted)
            .filter(|k| !self.pins.contains(k))
            .copied()
            .collect();
        extra.sort_by_key(|&key| (frame.cost(key), key));
        order.extend(extra);
        order
    }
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

// At 2:1 spacing the ±20% transition windows are disjoint.
fn blend(count: usize, edge: impl Fn(usize) -> f32, scale: f32, error: f32) -> (usize, u32) {
    for coarse in (1..count).rev() {
        let ratio = edge(coarse) * scale / error;
        let (lo, hi) = (0.8, 1.2);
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

pub(super) struct Proxy {
    pub rect: [f32; 4],
    pub nearest: f32,
}
pub(super) fn bounds(clip: Mat4, g: Grid, size: Vec2) -> Option<Proxy> {
    project_bounds(clip, g.lower, g.upper(), size)
}
pub(super) fn project_bounds(clip: Mat4, lo: Vec3, hi: Vec3, size: Vec2) -> Option<Proxy> {
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = Vec2::splat(f32::NEG_INFINITY);
    let mut behind = true;
    let mut outside = true;
    let mut crosses = false;
    let mut nearest = 0f32;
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
                let ndc = p.truncate() / p.w;
                nearest = nearest.max(ndc.z);
                let xy = ndc.xy();
                min = min.min(xy);
                max = max.max(xy);
            }
        }
    }
    if behind || outside {
        return None;
    }
    if crosses {
        return Some(Proxy {
            rect: [-1., -1., 1., 1.],
            nearest: 1.,
        });
    }
    let pad = Vec2::splat(4.) / size;
    min = (min - pad).max(Vec2::NEG_ONE);
    max = (max + pad).min(Vec2::ONE);
    // Conservative reverse-Z upper bound including arithmetic at a face.
    min.cmplt(max).all().then_some(Proxy {
        rect: [min.x, min.y, max.x, max.y],
        nearest: (nearest + 0.00002).min(1.),
    })
}

pub(crate) fn sample_mode(
    settings: VoxletSettings,
    shadow: bool,
    jitter: bool,
    frame: u32,
) -> (u32, bool) {
    if shadow {
        return (0, true);
    }
    match settings.sampling_for(jitter) {
        VoxletSampling::Temporal => (frame, false),
        VoxletSampling::Instance => (0, true),
        _ => (0, false),
    }
}

// Use the shared grid origin even when upper padding changes between mips.
// Signed screen positions wrap just like the shader's pixel hash.
pub(super) fn pixel_shift(clip: Mat4, grid: Grid, viewport: UVec4) -> u32 {
    let a = clip * grid.lower.extend(1.);
    if a.w <= 1e-5 {
        return 0;
    }
    let uv = a.xy() / a.w * Vec2::new(0.5, -0.5) + 0.5;
    let p = (viewport.xy().as_vec2() + uv * viewport.zw().as_vec2())
        .floor()
        .as_ivec2();
    (p.x as u32).wrapping_add(65537u32.wrapping_mul(p.y as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proxy_covers_near_plane_and_shift_wraps_offscreen() {
        let g = Grid {
            lower: Vec3::new(-1.5, -0.5, -0.5),
            edge: 0.25,
            dims: UVec3::splat(4),
        };
        let vp = UVec4::new(2, 3, 100, 200);
        let anchor = pixel_shift(Mat4::IDENTITY, g, vp);
        assert_eq!(anchor, (-23i32 + 153 * 65537) as u32);
        let mut projection = Mat4::IDENTITY;
        projection.z_axis.w = 1.;
        projection.w_axis.w = 0.;
        let proxy = bounds(projection, g, vp.zw().as_vec2()).unwrap();
        assert_eq!(proxy.nearest, 1.);
        assert_eq!(proxy.rect, [-1., -1., 1., 1.]);
        assert_eq!(size_of::<GpuInstance>(), 256);
    }

    #[test]
    fn adjacent_levels_have_continuous_coverage() {
        let edges = [0.25, 0.5, 1.];
        let choose = |scale| blend(3, |i| edges[i], scale, 1.);
        assert_eq!(choose(0.8), (2, 0));
        assert_eq!(choose(1.), (1, 8192));
        assert_eq!(choose(1.2), (1, 0));
        assert_eq!(choose(2.), (0, 8192));
        assert_eq!(choose(2.4), (0, 0));
        for edges in [[0.25, 0.5, 1.], [0.1, 0.2, 0.4]] {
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

    #[test]
    fn requests_name_their_fallback_partner_and_parents() {
        let id = Id::default();
        let keys = |set: &HashSet<Key>| {
            let mut levels: Vec<_> = set.iter().map(|key| key.1).collect();
            levels.sort_unstable();
            levels
        };
        let want = |requested, dither, regional| {
            let mut demand = Demand::default();
            demand.want(id, 4, requested, dither, regional);
            let Demand {
                pins,
                wanted,
                parents,
                cut_fields,
                ..
            } = demand;
            [pins, wanted, parents, cut_fields].map(|set| keys(&set))
        };
        assert_eq!(want(1, false, false), [vec![3], vec![1], vec![], vec![]]);
        assert_eq!(
            want(1, true, true),
            [vec![3], vec![1, 2], vec![2, 3], vec![1, 2]]
        );
        // The coarsest level has no parent to switch to.
        assert_eq!(want(2, true, true), [vec![3], vec![2, 3], vec![3], vec![2]]);
        assert_eq!(want(3, false, true), [vec![3], vec![3], vec![], vec![]]);
    }
}
