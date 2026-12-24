//! Fixed representations for controlled replays. Only compiled with cut-study.
//! The same single-asset plan is shared by every instance and light.
use super::*;
use anyhow::{Result, anyhow, ensure};
use levels::{pixel_shift, sample_mode};

/// Error budgets are in finest-cell units. At a particular projected size,
/// multiply by the projected finest edge to get screen-space error.
#[derive(Clone, Copy, Debug)]
pub enum CutPolicy {
    Whole(usize),
    Pair { level: usize, error: f32 },
    Hierarchy { error: f32 },
}

/// An offline selection. No device allocations until the trial is installed.
pub struct CutPlan {
    asset: VoxletAsset,
    policy: CutPolicy,
    base: usize,
    mask: u8,
    active: [usize; 4],
    // Per finest block, including padding. No payload copies.
    owners: Vec<u8>,
    decisions: Vec<u32>,
}

impl CutPlan {
    pub fn new(asset: &VoxletAsset, policy: CutPolicy, direct: &[Vec<f32>]) -> Result<Self> {
        let data = asset.decoded().ok_or_else(|| {
            anyhow!("fixed cuts need a decoded .voxlets asset, not a streamed one")
        })?;
        let levels = data.levels();
        ensure!(
            (2..=4).contains(&levels.len()),
            "expected two to four aligned levels"
        );
        let mut decisions = Vec::new();
        let (base, top) = match policy {
            CutPolicy::Whole(k) => (k, k),
            CutPolicy::Pair { level: k, error } => {
                ensure!(
                    k < levels.len() - 1 && error.is_finite() && error > 0.,
                    "invalid pair"
                );
                let (parent, errors) = data.cluster(k).unwrap();
                // Band one has a 0.5 px cap, so the production table tests
                // exactly error / 2^(k+1) against the adjacent score.
                decisions = cuts::cut_words(&levels[k], parent, errors, error / (2u32 << k) as f32);
                (k, k + 1)
            }
            CutPolicy::Hierarchy { error } => {
                ensure!(
                    error.is_finite() && error >= 0. && direct.len() == levels.len() - 1,
                    "missing direct errors"
                );
                for (scores, level) in direct.iter().zip(&levels[1..]) {
                    ensure!(
                        scores.len() == level.grid().cells() as usize / 64
                            && scores.iter().all(|v| v.is_finite() && *v >= 0.),
                        "invalid direct scores"
                    );
                }
                (0, levels.len() - 1)
            }
        };
        ensure!(top < levels.len(), "invalid mip");
        let fine = levels[0].grid();
        let mut owners = vec![u8::MAX; fine.cells() as usize / 64];
        let mut active = [0; 4];
        let mut mask = 0;
        // Process complete blocks from the roots down. Higher ancestors own
        // their entire footprint, including holes. Failed parents leave every
        // child undecided. At the base level the choice is unconditional.
        for k in (base..=top).rev() {
            let level = &levels[k];
            let grid = level.grid();
            let scale = 1u32 << k;
            for id in 0..grid.cells() as usize / 64 {
                let start = grid.coords(64 * id as u32) * scale;
                if owners[fine.index(start) as usize / 64] != u8::MAX {
                    continue;
                }
                if k > base {
                    let accept = match policy {
                        CutPolicy::Hierarchy { error } => {
                            error > 0. && direct[k - 1][id] * scale as f32 <= error
                        }
                        CutPolicy::Pair { .. } => decisions[id] & 2 != 0,
                        CutPolicy::Whole(_) => unreachable!(),
                    };
                    if !accept {
                        continue;
                    }
                }
                mask |= 1 << k;
                let h = &level.words()[3 * id..];
                active[k] += usize::from(h[0] | h[1] != 0);
                for child in 0..scale.pow(3) {
                    let c = start
                        + 4 * UVec3::new(
                            child % scale,
                            child / scale % scale,
                            child / (scale * scale),
                        );
                    if c.cmplt(fine.dims).all() {
                        let o = &mut owners[fine.index(c) as usize / 64];
                        ensure!(*o == u8::MAX, "overlapping cut");
                        *o = k as u8;
                    }
                }
            }
        }
        ensure!(!owners.contains(&u8::MAX), "gap in cut");
        Ok(Self {
            asset: asset.clone(),
            policy,
            base,
            mask,
            active,
            owners,
            decisions,
        })
    }
    /// Number of selected nonempty blocks per mip. Count a parent once.
    pub fn active(&self) -> [usize; 4] {
        self.active
    }
    /// Used for exact deduplication of candidate thresholds within one method.
    pub fn owners(&self) -> &[u8] {
        &self.owners
    }

    // Concatenate referenced mips once and relocate the payload starts. The
    // renderer looks up the block in this array with one owner map read.
    fn pack(&self, limit: usize) -> Result<(Vec<u32>, Vec<u32>)> {
        let levels = self.asset.data().levels();
        let mut offsets = [0u32; 4];
        let mut words = Vec::new();
        for (k, l) in levels.iter().enumerate() {
            if self.mask & (1 << k) == 0 {
                continue;
            }
            let start = words.len();
            ensure!(
                start + l.words().len() <= limit / 4 && start + l.words().len() <= 1 << 30,
                "selected mip set exceeds one storage binding"
            );
            offsets[k] = start as u32;
            words.extend_from_slice(l.words());
            let payload = start + 3 * (l.grid().cells() as usize / 64);
            // Empty blocks have no voxels to find.
            let headers = words[start..payload].as_chunks_mut::<3>().0.iter_mut();
            for h in headers.filter(|h| h[0] | h[1] != 0) {
                h[2] = payload as u32 + h[2] * l.fit().stride() as u32;
            }
        }
        let map = self
            .owners
            .iter()
            .enumerate()
            .map(|(id, &k)| {
                let coord = levels[0].grid().coords(64 * id as u32) >> u32::from(k);
                let header =
                    offsets[k as usize] + 3 * (levels[k as usize].grid().index(coord) / 64);
                (u32::from(k) << 30) | header
            })
            .collect();
        Ok((words, map))
    }

    /// Allocate only this candidate's fields, decisions and coarsest fallback.
    pub fn upload(&self, d: &wgpu::Device) -> Result<CutTrial> {
        let levels = self.asset.data().levels();
        let limit = d.limits().max_storage_buffer_binding_size as usize;
        let upload = |w: &[u32]| -> Result<Buffer> {
            ensure!(
                std::mem::size_of_val(w) <= limit,
                "storage binding too large"
            );
            Ok(buffer(d, bytemuck::cast_slice(w)))
        };
        let ordinary = |k: usize| upload(levels[k].words());
        let last = levels.len() - 1;
        let (layout, field, parent, decisions, mask) = match self.policy {
            CutPolicy::Whole(k) => (Layout::Regular, ordinary(k)?, None, None, 1 << k),
            CutPolicy::Pair { level: k, .. } => (
                Layout::Cuts,
                ordinary(k)?,
                Some(ordinary(k + 1)?),
                Some(upload(&self.decisions)?),
                3 << k,
            ),
            CutPolicy::Hierarchy { .. } => {
                let (words, map) = self.pack(limit)?;
                (
                    Layout::Hierarchy,
                    upload(&words)?,
                    None,
                    Some(upload(&map)?),
                    self.mask,
                )
            }
        };
        let pin = (mask & (1 << last) == 0)
            .then(|| ordinary(last))
            .transpose()?;
        Ok(CutTrial {
            phase: 0,
            fixed: Some(Fixed {
                asset: self.asset.clone(),
                base: self.base,
                layout,
                field,
                parent,
                decisions,
                pin,
                resident_levels: (mask | (1 << last)).count_ones() as usize,
            }),
        })
    }
}

/// RenderApp resource for single-asset replays. Default runs the ordinary
/// selector with the same initial phase and cold cache as fixed candidates.
#[derive(Resource, Default)]
pub struct CutTrial {
    pub(super) phase: u32,
    pub(super) fixed: Option<Fixed>,
}
pub(super) struct Fixed {
    asset: VoxletAsset,
    base: usize,
    layout: Layout,
    field: Buffer,
    parent: Option<Buffer>,
    decisions: Option<Buffer>,
    pin: Option<Buffer>,
    resident_levels: usize,
}

impl Fixed {
    pub(super) fn draws(
        &self,
        phase: u32,
        scene: &Scene,
        cache: &mut Cache,
        views: &Views,
        stats: &mut VoxletStats,
        dev: &wgpu::Device,
    ) {
        let table = self.decisions.as_ref().map_or(0, Buffer::size);
        let bytes = self.field.size()
            + self.parent.as_ref().map_or(0, Buffer::size)
            + self.pin.as_ref().map_or(0, Buffer::size)
            + table;
        *stats = VoxletStats {
            assets: scene.assets.len(),
            instances: scene.instances.len(),
            resident_levels: self.resident_levels,
            cut_table_bytes: table as usize,
            resident_bytes: bytes as usize,
            ..default()
        };
        if scene
            .assets
            .values()
            .any(|a| !Arc::ptr_eq(&a.0, &self.asset.0))
        {
            stats.missing_instances = scene.instances.len();
            return;
        }
        let l = &self.asset.data().levels()[self.base];
        for (id, view, shadow, jitter, resolution) in views {
            let viewport = view.main_pass_viewport(resolution);
            let size = viewport.zw().as_vec2();
            if size.min_element() <= 0. {
                continue;
            }
            let vp = view.clip_from_world.unwrap_or_else(|| {
                view.clip_from_view * view.world_from_view.to_matrix().inverse()
            });
            let (phase, anchored) = sample_mode(scene.settings, shadow, jitter, phase);
            let items: Vec<_> = scene
                .instances
                .iter()
                .filter(|i| !shadow || i.shadows)
                .filter_map(|i| {
                    let clip = vp * i.model;
                    let shift = if anchored {
                        pixel_shift(clip, l.grid(), viewport)
                    } else {
                        0
                    };
                    let proxy = bounds(clip, l.grid(), size)?;
                    Some(i.gpu((l.grid(), l.fit()), proxy, 0, phase, shift))
                })
                .collect();
            if items.is_empty() {
                continue;
            }
            if shadow {
                stats.shadow_level = Some(self.base);
            } else {
                stats.camera_level = Some(self.base);
            }
            let max =
                dev.limits().max_storage_buffer_binding_size as usize / size_of::<GpuInstance>();
            for group in items.chunks(max) {
                let instances = buffer(dev, bytemuck::cast_slice(group));
                let cuts = self
                    .parent
                    .as_ref()
                    .map(|_| buffer(dev, bytemuck::cast_slice(&vec![2u32; group.len()])));
                stats.instance_bytes +=
                    (instances.size() + cuts.as_ref().map_or(0, Buffer::size)) as usize;
                stats.batches += 1;
                cache.draws.entry(id).or_default().push(Batch {
                    index: None,
                    instances,
                    cuts,
                    count: group.len() as u32,
                    decisions: self.decisions.clone(),
                    field: self.field.clone().into(),
                    parent: self.parent.clone().map(Into::into),
                    layout: self.layout,
                    decoder: 0,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> VoxletAsset {
        with_blocks(|_| true)
    }

    /// Puts one voxel into every block that `filled` picks by its number.
    fn with_blocks(filled: impl Fn(u32) -> bool) -> VoxletAsset {
        let mut g = Grid {
            lower: Vec3::splat(-2.),
            edge: 0.125,
            dims: UVec3::new(28, 4, 4),
        };
        let mut levels = vec![];
        for k in 0..3 {
            let record = [
                0xaabbcc + k,
                0x3c00,
                0x3c000000,
                0x3c000000,
                1f32.to_bits(),
                0,
            ];
            let blocks = (0..g.cells() / 64).filter(|&i| filled(i));
            let cells = blocks.map(|i| (64 * i, record));
            levels.push(Level::pack(g, Fit::Scalar, cells).unwrap());
            g = voxlets::cluster_grid(g);
        }
        Voxels::from_calibrated([3; 16], levels, vec![vec![0., 0., 0.1, 0.4], vec![0., 0.]])
            .unwrap()
            .into()
    }

    #[test]
    fn direct_cost_overrides_adjacent_and_relocates_partial_parent() {
        let asset = fixture();
        let policy = CutPolicy::Hierarchy { error: 0.2 };
        let direct = vec![vec![1., 1., 0.1, 0.4], vec![0., 0.1]];
        let plan = CutPlan::new(&asset, policy, &direct).unwrap();
        assert_eq!(plan.owners(), [2, 2, 2, 2, 1, 1, 0]);
        assert_eq!(plan.active(), [1, 1, 1, 0]);
        assert!(plan.pack(16).is_err());
        let (packed, owners) = plan.pack(16384).unwrap();
        for (i, code) in owners.into_iter().enumerate() {
            let k = code >> 30;
            let address = (code & 0x3fffffff) as usize;
            let first = packed[address + 2] as usize;
            assert_eq!(k, u32::from(plan.owners()[i]));
            assert_eq!(packed[first], 0xaabbcc + k);
        }
        let pair = CutPlan::new(
            &asset,
            CutPolicy::Pair {
                level: 0,
                error: 0.2,
            },
            &[],
        )
        .unwrap();
        assert_eq!(pair.owners(), [1, 1, 1, 1, 1, 1, 0]);
        let small = CutPlan::new(&asset, CutPolicy::Whole(2), &[]).unwrap();
        assert_eq!(small.owners(), [2; 7]);
        assert_eq!(small.active(), [0, 0, 2, 0]);
        assert!(CutPlan::new(&asset, policy, &[]).is_err());
        let mut invalid = direct;
        invalid[1][0] = f32::NAN;
        assert!(CutPlan::new(&asset, policy, &invalid).is_err());
    }

    #[test]
    fn blocks_can_be_empty() {
        let filled = |i| i % 3 == 1;
        let asset = with_blocks(filled);
        let plan = CutPlan::new(&asset, CutPolicy::Whole(0), &[]).unwrap();
        let (packed, map) = plan.pack(16384).unwrap();
        assert_eq!(map.len(), 7);
        for (i, header) in (0..).zip(map) {
            let header = header as usize;
            assert_eq!(packed[header], u32::from(filled(i)));
            if filled(i) {
                assert_eq!(packed[packed[header + 2] as usize], 0xaabbcc);
            }
        }
    }

    #[test]
    fn streamed_assets_are_refused_without_a_panic() {
        let mut file = vec![];
        voxlets::stream::write(fixture().data(), default(), |_| Ok(None), &mut file).unwrap();
        let source = Arc::new(crate::MemoryRanges(file.into()));
        let asset = bevy::tasks::block_on(VoxletAsset::open(source)).unwrap();
        let error = CutPlan::new(&asset, CutPolicy::Whole(0), &[])
            .err()
            .unwrap();
        assert!(error.to_string().contains("streamed"));
    }
}
