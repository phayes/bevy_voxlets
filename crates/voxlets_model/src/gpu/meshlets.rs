//! Build meshlets at several levels of detail and limit how much surface area they can lose.
use super::*;
use crate::{MeshletSettings, ModelLayout, ModelLod};
use pecania::workgroup::{
    MeshletGroup, MeshletHierarchy, MeshletLodOptions, MeshletOptions,
    gpu::{MeshletInput, MeshletLod, MeshletLodInput, VertexAttributes},
};

/// Matches `Params` in `split.wesl`.
#[derive(Clone, Copy, Default, Pod, Zeroable)]
#[repr(C)]
struct SplitParams {
    width: u32,
    count: u32,
    first: u32,
    surface: u32,
    surfaces: u32,
    slots: u32,
    pad: [u32; 2],
}

pub(super) struct Pipelines {
    split: w::ComputePipeline,
    join: w::ComputePipeline,
    claim: w::ComputePipeline,
    lock: w::ComputePipeline,
}

impl Pipelines {
    pub fn new(compile: impl Fn(&'static str) -> w::ComputePipeline) -> Self {
        Self {
            split: compile("split"),
            join: compile("join"),
            claim: compile("claim"),
            lock: compile("lock"),
        }
    }
}

/// Vertex data split into position and attribute buffers for Pecania.
struct Prepared {
    positions: w::Buffer,
    attributes: w::Buffer,
    /// Vertices that must stay in place, because another surface touches them.
    locks: Option<w::Buffer>,
}

impl Shared {
    /// Builds the meshlets for every entry in [`ModelLayout::lods`]. Waits for the GPU many
    /// times.
    pub(super) fn lods(
        &self,
        source: &GpuSource,
        layout: &ModelLayout,
        settings: &MeshletSettings,
    ) -> Result<Vec<MeshletLod>> {
        let options = MeshletLodOptions {
            meshlets: MeshletOptions {
                max_vertices: settings.max_vertices,
                max_triangles: settings.max_triangles,
                min_triangles: MeshletOptions::default()
                    .min_triangles
                    .min(settings.max_triangles),
                ..Default::default()
            },
            group_size: settings.group_size,
            ..Default::default()
        };

        // Prepare each surface once, even if several builds use it.
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let mut prepared: Vec<Option<Prepared>> = vec![];
        prepared.resize_with(source.surfaces.len(), || None);
        for &ModelLod { surface, .. } in &layout.lods {
            if prepared[surface].is_none() {
                let ready = self.split(&mut encoder, &source.surfaces[surface]);
                prepared[surface] = Some(ready.with_context(|| label(source, surface))?);
            }
        }
        for surfaces in layout.neighbours() {
            self.lock(&mut encoder, source, &surfaces, &mut prepared)?;
        }
        self.submit(encoder)?;

        let lods = layout.lods.iter().map(|lod| {
            let ready = prepared[lod.surface].as_ref().unwrap();
            let [n, t] = [lod.normal_weight, lod.uv_weight];
            let input = MeshletLodInput {
                mesh: MeshletInput {
                    positions: &ready.positions,
                    indices: &source.surfaces[lod.surface].indices,
                },
                attributes: Some(VertexAttributes {
                    values: &ready.attributes,
                    weights: &[n, n, n, t, t],
                }),
                locks: ready.locks.as_ref(),
            };
            let triangles = source.scene.surfaces[lod.surface].triangles;
            let built = self
                .runtime
                .build_meshlet_lod(&self.queue, input, triangles, options);
            let built = built.with_context(|| label(source, lod.surface))?;
            validate(&built.hierarchy).with_context(|| label(source, lod.surface))?;
            Ok(built)
        });
        lods.collect()
    }

    /// Separates positions from normals and texture coordinates before simplification.
    fn split(&self, encoder: &mut w::CommandEncoder, surface: &GpuSurface) -> Result<Prepared> {
        let count = surface.vertex_count;
        let positions = self.output(u64::from(count) * 16)?;
        let attributes = self.output(u64::from(count) * 20)?;
        let params = SplitParams {
            width: self.width(count),
            count,
            ..Default::default()
        };
        let entries = [
            (1, surface.vertices.as_entire_binding()),
            (2, positions.as_entire_binding()),
            (3, attributes.as_entire_binding()),
        ];
        self.dispatch(encoder, &self.lod.split, &params, count, &entries);
        Ok(Prepared {
            positions,
            attributes,
            locks: None,
        })
    }

    /// Locks shared vertices so simplification cannot open gaps between surfaces.
    fn lock(
        &self,
        encoder: &mut w::CommandEncoder,
        source: &GpuSource,
        surfaces: &[usize],
        prepared: &mut [Option<Prepared>],
    ) -> Result<()> {
        // Compare positions across all surfaces in this set.
        let counts = surfaces.iter().map(|&s| source.surfaces[s].vertex_count);
        let total = counts
            .clone()
            .try_fold(0u32, |sum, n| sum.checked_add(n))
            .context("an object has too many vertices")?;
        let all = self.output(u64::from(total) * 16)?;
        let mut first = 0;
        let mut jobs = vec![];
        for (i, (&surface, count)) in surfaces.iter().zip(counts).enumerate() {
            let ready = prepared[surface].as_mut().unwrap();
            let [start, bytes] = [first, count].map(|n| u64::from(n) * 16);
            encoder.copy_buffer_to_buffer(&ready.positions, 0, &all, start, bytes);
            let locks = self.output(u64::from(count) * 4)?;
            ready.locks = Some(locks.clone());
            let params = SplitParams {
                width: self.width(count),
                count,
                first,
                surface: i as u32,
                surfaces: surfaces.len() as u32,
                ..Default::default()
            };
            jobs.push((params, locks));
            first += count;
        }
        let slots = total.checked_mul(2);
        let slots = slots.context("an object has too many vertices")?;
        let table = self.output(u64::from(slots) * 4)?;
        let places = self.output(u64::from(total) * 4)?;
        let params = SplitParams {
            width: self.width(total),
            count: total,
            slots,
            ..Default::default()
        };
        let entries = [
            (2, all.as_entire_binding()),
            (7, table.as_entire_binding()),
            (8, places.as_entire_binding()),
        ];
        self.dispatch(encoder, &self.lod.join, &params, total, &entries);

        // All surfaces must claim their positions before we lock positions with multiple owners.
        let owners = self.output(u64::from(total) * 8)?;
        let places = (4, places.as_entire_binding());
        let owners = (5, owners.as_entire_binding());
        for (params, _) in &jobs {
            let entries = [places.clone(), owners.clone()];
            self.dispatch(encoder, &self.lod.claim, params, params.count, &entries);
        }
        for (params, locks) in &jobs {
            let entries = [
                places.clone(),
                owners.clone(),
                (6, locks.as_entire_binding()),
            ];
            self.dispatch(encoder, &self.lod.lock, params, params.count, &entries);
        }
        Ok(())
    }
}

fn label(source: &GpuSource, surface: usize) -> String {
    let name = source.scene.surfaces[surface].name.as_deref();
    format!(
        "building meshlets for {}",
        crate::import::label("surface", surface, name)
    )
}

/// Checks the hierarchy, areas, bounds and group order required for drawing.
pub(super) fn validate(hierarchy: &MeshletHierarchy) -> Result<()> {
    if let Err(fault) = hierarchy.validate() {
        bail!("the meshlet tables are damaged: {fault:?}");
    }
    ensure!(
        hierarchy
            .groups
            .iter()
            .all(|g| g.area_left.is_finite() && g.area_left >= 0.),
        "a meshlet group has an invalid area"
    );
    let finite = |values: &[f32]| values.iter().all(|x| x.is_finite());
    ensure!(
        hierarchy.bounds.iter().all(|b| {
            finite(&b.cone)
                && finite(&b.low)
                && finite(&b.high)
                && b.area.is_finite()
                && b.area >= 0.
                && (0..3).all(|k| b.low[k] <= b.high[k])
        }),
        "a meshlet has invalid bounds"
    );
    // Limits spread from finer groups to coarser ones, so the finer ones must come first.
    let ordered = |m: &pecania::workgroup::Meshlet| m.source == u32::MAX || m.source < m.group;
    ensure!(
        hierarchy.meshlets.iter().all(ordered),
        "a meshlet comes before the group it was made from"
    );
    Ok(())
}

/// Prevents replacements that retain less than `keep_area` of the surface.
/// The tables must have passed [`validate`]. Mark blocked groups with maximum error,
/// then block every coarser group that depends on them to avoid drawing both versions.
pub(super) fn limited(hierarchy: &MeshletHierarchy, keep_area: f32) -> Vec<MeshletGroup> {
    let mut groups = hierarchy.groups.clone();
    for i in 0..groups.len() {
        let group = groups[i];
        let start = group.first_meshlet as usize;
        let own = &hierarchy.meshlets[start..start + group.meshlet_count as usize];
        let blocked = |m: &pecania::workgroup::Meshlet| {
            m.source != u32::MAX && groups[m.source as usize].error == f32::MAX
        };
        if group.area_left < keep_area || own.iter().any(blocked) {
            groups[i].error = f32::MAX;
        }
    }
    groups
}

/// CPU tables for choosing which meshlets to draw for one mesh.
#[derive(Clone, Debug)]
pub struct MeshletTables {
    /// Use these groups in place of the original hierarchy's groups to enforce `keep_area`.
    pub groups: Vec<MeshletGroup>,
    /// Group indices in decreasing order of simplification error.
    pub order: Vec<u32>,
    pub limits: MeshletLimits,
}

impl MeshletTables {
    /// Set `keep_area` to the minimum fraction of surface area to retain, from 0 to 1.
    /// For example, 0.8 rules out simplifications that lose more than 20% of the area.
    ///
    /// Returns an error if the hierarchy is damaged or `keep_area` is out of range.
    pub fn new(hierarchy: &MeshletHierarchy, keep_area: f32) -> Result<Self> {
        ensure!(
            (0. ..=1.).contains(&keep_area),
            "keep_area must be 0 to 1, not {keep_area}"
        );
        validate(hierarchy)?;
        Ok(Self::from_valid(hierarchy, keep_area))
    }

    /// Does the same for a hierarchy that has passed [`validate`].
    pub(super) fn from_valid(hierarchy: &MeshletHierarchy, keep_area: f32) -> Self {
        let groups = limited(hierarchy, keep_area);
        let (limits, order) = MeshletLimits::new(hierarchy, &groups);
        Self {
            groups,
            order,
            limits,
        }
    }
}

/// Upper bounds for sizing a view's draw lists before the GPU selects meshlets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshletLimits {
    /// The error of each group, largest first.
    groups: Vec<f32>,
    /// Errors after one more simplification per meshlet, sorted smallest first.
    own: Vec<f32>,
    /// Current meshlet errors, sorted smallest first.
    source: Vec<f32>,
    /// Bounding sphere of all groups, with centre in xyz and radius in w.
    pub sphere: glam::Vec4,
    /// Estimated width in mesh units, equal to the square root of a quarter of the original
    /// surface area. A thin twig can have a much smaller width than its bounding diameter.
    pub width: f32,
}

impl MeshletLimits {
    /// Returns the limits for groups from [`limited`], and the order to test groups in.
    pub(super) fn new(hierarchy: &MeshletHierarchy, groups: &[MeshletGroup]) -> (Self, Vec<u32>) {
        let mut order: Vec<_> = (0..groups.len() as u32).collect();
        order.sort_by(|&a, &b| {
            let [a, b] = [a, b].map(|g| groups[g as usize].error);
            b.total_cmp(&a)
        });
        let error = |g: u32| groups.get(g as usize).map_or(0., |g| g.error);
        let meshlets = hierarchy.meshlets.iter();
        let mut limits = Self::from_errors(
            groups.iter().map(|g| g.error).collect(),
            meshlets.map(|m| [error(m.group), error(m.source)]),
            hierarchy.nodes.first().map_or([0.; 4], |n| n.sphere).into(),
        );

        // A closed convex shape projects to a quarter of its surface area on average.
        let original = hierarchy.meshlets.iter().zip(&hierarchy.bounds);
        let original = original.filter(|(m, _)| m.source == u32::MAX);
        let area: f64 = original.map(|(_, b)| f64::from(b.area)).sum();
        limits.width = (area / 4.).sqrt() as f32;
        (limits, order)
    }

    /// Pass one error per group and one `[group_error, source_error]` pair per meshlet.
    /// Use `f32::MAX` for a group with no simpler replacement and zero for the source
    /// error of an original meshlet. Supply the bounding sphere as `[x, y, z, radius]`.
    /// This constructor sets [`Self::width`] to zero.
    pub fn from_errors(
        mut groups: Vec<f32>,
        meshlets: impl IntoIterator<Item = [f32; 2]>,
        sphere: glam::Vec4,
    ) -> Self {
        let (mut own, mut source): (Vec<_>, Vec<_>) =
            meshlets.into_iter().map(|[a, b]| (a, b)).unzip();
        groups.sort_by(|a, b| b.total_cmp(a));
        own.sort_by(f32::total_cmp);
        source.sort_by(f32::total_cmp);
        Self {
            groups,
            own,
            source,
            sphere,
            width: 0.,
        }
    }

    /// Returns how many groups have a larger error than `error`. They come first in
    /// [`GpuTables::order`](super::GpuTables::order).
    pub fn groups(&self, error: f32) -> u32 {
        self.groups.partition_point(|&e| e > error) as u32
    }

    /// Upper bound on the meshlets drawn for one placement. Pass the maximum acceptable
    /// errors at its nearest and farthest points, with `near <= far`.
    pub fn meshlets(&self, near: f32, far: f32) -> u32 {
        // Exclude meshlets that are too detailed even up close or too coarse even at the
        // far end. These sets are disjoint because source error cannot exceed group error.
        let detailed = self.own.partition_point(|&e| e <= near);
        let simple = self.source.len() - self.source.partition_point(|&e| e <= far);
        self.own.len().saturating_sub(detailed + simple) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pecania::workgroup::{Meshlet, MeshletGroupStatus};

    /// Each tuple gives a group's error, remaining area fraction and source group indices.
    fn tables(groups: &[(f32, f32, &[u32])]) -> MeshletHierarchy {
        let mut tables = MeshletHierarchy::default();
        for (g, &(error, area_left, sources)) in groups.iter().enumerate() {
            let mut group: MeshletGroup = Zeroable::zeroed();
            group.error = error;
            group.area_left = area_left;
            group.first_meshlet = tables.meshlets.len() as u32;
            group.meshlet_count = sources.len() as u32;
            tables.groups.push(group);
            tables
                .meshlets
                .extend(sources.iter().map(|&source| Meshlet {
                    group: g as u32,
                    source,
                    ..Zeroable::zeroed()
                }));
        }
        assert_eq!(tables.groups[0].status(), MeshletGroupStatus::Simplified);
        tables
    }

    /// Lists the meshlets to draw at one error limit.
    fn drawn(tables: &MeshletHierarchy, groups: &[MeshletGroup], limit: f32) -> Vec<usize> {
        let coarse = |g: u32| g == u32::MAX || groups[g as usize].error <= limit;
        let picks = |m: &Meshlet| coarse(m.source) && !coarse(m.group);
        let meshlets = tables.meshlets.iter().enumerate();
        meshlets.filter(|(_, m)| picks(m)).map(|(i, _)| i).collect()
    }

    #[test]
    fn only_original_meshlets_count_towards_the_width() {
        const NONE: u32 = u32::MAX;
        let mut tables = tables(&[(1., 0.5, &[NONE, NONE]), (f32::MAX, 1., &[0])]);
        let areas = [40., 24., 32.];
        tables.bounds = areas
            .map(|area| pecania::workgroup::MeshletBounds {
                area,
                ..Zeroable::zeroed()
            })
            .to_vec();
        let (limits, _) = MeshletLimits::new(&tables, &tables.groups);
        assert_eq!(limits.width, 4.);
    }

    #[test]
    fn a_limit_spreads_to_every_coarser_group() {
        const NONE: u32 = u32::MAX;
        // Groups 0 and 1 merge into 2, and 2 into 3. Only group 0 loses too much.
        let tables = tables(&[
            (1., 0.5, &[NONE, NONE]),
            (2., 0.9, &[NONE]),
            (3., 0.9, &[0, 1]),
            (f32::MAX, 0.9, &[2]),
        ]);
        let free = limited(&tables, 0.);
        assert_eq!(free, tables.groups);
        assert_eq!(drawn(&tables, &free, 0.5), [0, 1, 2]);
        assert_eq!(drawn(&tables, &free, 1.5), [2, 3]);
        assert_eq!(drawn(&tables, &free, 2.5), [3, 4]);
        assert_eq!(drawn(&tables, &free, 9.), [5]);

        // Group 0 stays detailed. Group 1 may still change, but nothing coarser may.
        let held = limited(&tables, 0.8);
        assert_eq!(drawn(&tables, &held, 1.5), [0, 1, 2]);
        assert_eq!(drawn(&tables, &held, 2.5), [0, 1, 4]);
        assert_eq!(drawn(&tables, &held, 9.), [0, 1, 4]);

        // At one distance the count is exact. Across a range it must cover the union of
        // all meshlets selected at those distances.
        for groups in [free, held] {
            let (limits, order) = MeshletLimits::new(&tables, &groups);
            let errors = [0., 0.5, 1., 1.5, 2., 2.5, 3., 9.];
            for (i, &near) in errors.iter().enumerate() {
                let mut all = std::collections::BTreeSet::new();
                for &far in &errors[i..] {
                    all.extend(drawn(&tables, &groups, far));
                    assert!(limits.meshlets(near, far) as usize >= all.len());
                }
                let own = drawn(&tables, &groups, near);
                assert_eq!(limits.meshlets(near, near) as usize, own.len());

                // Every group with something to draw is among the first in the list.
                let tested = &order[..limits.groups(near) as usize];
                let used = own.iter().map(|&m| tables.meshlets[m].group);
                assert!(used.into_iter().all(|g| tested.contains(&g)));
                assert_eq!(
                    tested.len(),
                    groups.iter().filter(|g| g.error > near).count()
                );
            }
        }
    }
}
