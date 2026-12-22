//! Turn level requests into instances of fields that are ready, then into batches
//! that share one draw.
use super::*;

/// Draw the requested level when ready. While it loads, keep the previous finer level
/// if available, then try coarser levels in order.
fn available(
    requested: usize,
    mips: usize,
    shown: Option<usize>,
    ready: impl Fn(usize) -> bool,
) -> Option<usize> {
    if ready(requested) {
        return Some(requested);
    }
    shown
        .filter(|&k| k < requested && ready(k))
        .or_else(|| (requested + 1..mips).find(|&k| ready(k)))
}

// Bound the existing projection metric at the nearest depth of the
// transformed grid. Increase detail immediately, but wait for a 10%
// margin before returning to a coarser cut.
fn cut_band(scale: f32, old: Option<usize>) -> usize {
    let bands = cuts::BANDS;
    bands
        .iter()
        .enumerate()
        .position(|(i, &limit)| {
            let margin = if old.is_some_and(|last| i < last) {
                0.9
            } else {
                1.
            };
            scale <= limit * margin
        })
        .unwrap_or(bands.len())
}

/// Instances grouped by view and field.
#[derive(Default)]
pub(super) struct Groups {
    pub instances: HashMap<(Entity, Key), Vec<GpuInstance>>,
    /// One mask for each instance of a group that chooses detail per region. Other
    /// groups have no entry.
    bands: HashMap<(Entity, Key), Vec<u32>>,
    /// Bands chosen in the previous frame.
    old_bands: HashMap<(RetainedViewEntity, Entity, usize), usize>,
}

impl Groups {
    /// Group the visible requests. A request falls back to another level while its own
    /// is unavailable, and is left out if no level is ready.
    pub fn collect(
        frame: &Frame,
        requests: Vec<Request>,
        cache: &mut Cache,
        stats: &mut VoxletStats,
    ) -> Self {
        let shown = std::mem::take(&mut cache.shown);
        let mut groups = Self {
            old_bands: std::mem::take(&mut cache.cuts),
            ..default()
        };
        for r in requests {
            let Request { item, asset, .. } = r;
            let history = asset.stream().map(|_| (r.retained, item.entity));
            let last = history.and_then(|h| shown.get(&h).copied());
            let ready = |k| cache.ready((item.id, k));
            let Some(k) = available(r.requested, asset.mips(), last, ready) else {
                stats.missing_instances += 1;
                continue;
            };

            // Never dither a missing partner. A delayed upload or an eviction
            // promotes the available level to full coverage immediately.
            let dual = r.cut != 0 && k == r.requested && ready(k + 1);
            if k != r.requested || (r.cut != 0 && !dual) {
                stats.fallback_instances += 1;
            }
            stats.blended_views += usize::from(dual);

            if let Some(history) = history {
                cache.shown.insert(history, k);
                // Keep the replacement field in GPU memory while it remains visible.
                if k != r.requested {
                    cache.buffers.get_mut(&(item.id, k)).unwrap().used = frame.scene.frame;
                }
            }
            for coarse in 0..=usize::from(dual) {
                let mix = if dual {
                    (r.cut << 1) | ((coarse as u32) << 15)
                } else {
                    0
                };
                groups.push(frame, &r, k + coarse, mix, cache, stats);
            }
        }
        groups
    }

    /// Add one instance of level `k`, unless its bounds are outside the view.
    fn push(
        &mut self,
        frame: &Frame,
        r: &Request,
        k: usize,
        mix: u32,
        cache: &mut Cache,
        stats: &mut VoxletStats,
    ) {
        let item = r.item;
        let mip = r.asset.mip(k);
        let group = (r.view, (item.id, k));

        // A coarser region can cover cells that are empty at this level, so cuts
        // need the bounds of the whole grid.
        let cuts = frame.scene.settings.for_view(r.shadow) == VoxletTraversal::Cuts;
        let proxy = if cuts {
            bounds(r.clip, mip.grid, r.size)
        } else {
            mip.bounds
                .and_then(|(lo, hi)| project_bounds(r.clip, lo, hi, r.size))
        };
        let Some(proxy) = proxy else {
            return;
        };
        if cuts {
            if let Some(scale) = region_scale(frame, r, k, mip.grid, cache, stats) {
                let history = (r.retained, item.entity, k);
                let band = cut_band(scale, self.old_bands.get(&history).copied());
                cache.cuts.insert(history, band);
                stats.cut_bands[band] += 1;
                self.bands.entry(group).or_default().push(1 << band);
            } else {
                stats.cut_bands[6] += 1;
            }
        }

        let level = if r.shadow {
            &mut stats.shadow_level
        } else {
            &mut stats.camera_level
        };
        *level = Some(level.map_or(k, |old| old.min(k)));
        let mut instance = item.gpu((mip.grid, mip.fit), proxy, mix, r.phase, r.shift);
        if !r.shadow {
            frame.share_with_far_mesh(item.entity, &mut instance);
        }
        self.instances.entry(group).or_default().push(instance);
    }

    /// Upload the groups and queue one or more draws for each of them.
    pub fn submit(self, frame: &Frame, cache: &mut Cache, stats: &mut VoxletStats) {
        let max = frame.limit / size_of::<GpuInstance>();
        for ((view, key), items) in self.instances {
            let resident = &cache.buffers[&key];
            for (part, group) in items.chunks(max).enumerate() {
                let cuts = self.bands.get(&(view, key)).and_then(|masks| {
                    let start = part * max;
                    let masks = &masks[start..start + group.len()];
                    let active = resident.decisions.as_ref().unwrap().active_bands;
                    if masks.iter().all(|mask| mask & active == 0) {
                        stats.fine_only_instances += group.len();
                        return None;
                    }
                    stats.instance_bytes += group.len() * 4;
                    Some(buffer(frame.dev, bytemuck::cast_slice(masks)))
                });
                let instances = buffer(frame.dev, bytemuck::cast_slice(group));
                stats.instance_bytes += instances.size() as usize;
                // Only batches with an admitted decision table and at least
                // one active band need the parent or a cut-aware pipeline.
                let (decisions, parent, layout) = if cuts.is_some() {
                    (
                        Some(resident.decisions.as_ref().unwrap().buffer.clone()),
                        Some(cache.buffers[&(key.0, key.1 + 1)].buffer.clone()),
                        Layout::Cuts,
                    )
                } else {
                    (None, None, Layout::Regular)
                };
                cache.draws.entry(view).or_default().push(Batch {
                    index: None,
                    decisions,
                    cuts,
                    parent,
                    instances,
                    field: resident.buffer.clone(),
                    count: group.len() as u32,
                    layout,
                    decoder: resident.codec.decoder(),
                });
                stats.batches += 1;
            }
        }
    }
}

/// Largest size in pixels of a cell in level `k`, whose grid is `g`. Use it to decide
/// which regions switch to the parent. Returns `None` if the whole level must keep its
/// own detail, and counts the reason.
fn region_scale(
    frame: &Frame,
    r: &Request,
    k: usize,
    g: Grid,
    cache: &Cache,
    stats: &mut VoxletStats,
) -> Option<f32> {
    let id = r.item.id;
    if k + 1 == r.asset.mips() || frame.tolerance == 0. {
        stats.fine_only_instances += 1;
        return None;
    }
    if !cache.ready((id, k + 1)) {
        stats.missing_cut_parents += 1;
        return None;
    }
    if cache.buffers[&(id, k)].decisions.is_none() {
        stats.deferred_cut_tables += 1;
        return None;
    }

    // Measure at the nearest corner of the grid.
    let row = r.clip.row(3);
    let nearest = row.w
        + row.truncate().dot(g.lower)
        + row.truncate().min(Vec3::ZERO).dot(g.upper() - g.lower);
    Some(if nearest > 0. {
        pixel_scale(r.clip, r.size, nearest) * g.edge
    } else {
        f32::INFINITY
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuts_refine_at_the_limit_but_require_a_margin_to_coarsen() {
        assert_eq!(cut_band(0.5, None), 1);
        assert_eq!(cut_band(0.501, Some(1)), 2);
        assert_eq!(cut_band(0.49, Some(2)), 2);
        assert_eq!(cut_band(0.44, Some(2)), 1);
        assert_eq!(cut_band(f32::INFINITY, None), 6);
    }

    #[test]
    fn streamed_replacements_keep_the_previous_mip_until_complete() {
        let pick = |requested, shown, ready: &[usize]| {
            available(requested, 4, shown, |k| ready.contains(&k))
        };
        assert_eq!(pick(1, Some(0), &[0, 3]), Some(0));
        assert_eq!(pick(1, Some(0), &[0, 1, 3]), Some(1));
        // Even after eviction the coarsest level remains available.
        assert_eq!(pick(1, Some(0), &[3]), Some(3));
        assert_eq!(pick(0, Some(3), &[1, 3]), Some(1));
        assert_eq!(pick(1, None, &[0, 2, 3]), Some(2));
        assert_eq!(pick(1, Some(2), &[]), None);
    }
}
