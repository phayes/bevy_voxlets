//! Build meshlets at several levels of detail.
use super::*;
use crate::{MeshletSettings, ModelLayout, ModelLod};
use lodlets::selection::validate_hierarchy;
use pecania::workgroup::{
    MeshletLodOptions, MeshletOptions,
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
    colors: u32,
    pad: u32,
}

/// Original surface vertices and optional colours used to build the meshlets.
#[derive(Clone, Copy)]
pub(super) struct Originals<'a> {
    /// Both the vertex buffer and any colour buffer require `COPY_SRC`.
    pub vertices: &'a w::Buffer,
    pub colors: Option<&'a w::Buffer>,
    pub count: u32,
}

pub(super) struct Pipelines {
    split: w::ComputePipeline,
    join: w::ComputePipeline,
    claim: w::ComputePipeline,
    lock: w::ComputePipeline,
    grow: w::ComputePipeline,
}

impl Pipelines {
    pub fn new(compile: impl Fn(&'static str) -> w::ComputePipeline) -> Self {
        Self {
            split: compile("split"),
            join: compile("join"),
            claim: compile("claim"),
            lock: compile("lock"),
            grow: compile("grow"),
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
    ) -> Result<Vec<GpuLod>> {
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
        let mut batches = Batches::new(self);
        let mut prepared: Vec<Option<Prepared>> = vec![];
        prepared.resize_with(source.surfaces.len(), || None);
        for &ModelLod { surface, .. } in &layout.lods {
            if prepared[surface].is_none() {
                let ready = self.split(batches.step()?, &source.surfaces[surface]);
                prepared[surface] = Some(ready.with_context(|| label(source, surface))?);
            }
        }
        for surfaces in layout.neighbours() {
            self.lock(&mut batches, source, &surfaces, &mut prepared)?;
        }
        batches.submit()?;

        let mut batches = Batches::new(self);
        let lods = layout.lods.iter().map(|lod| {
            let ready = prepared[lod.surface].as_ref().unwrap();
            let own = &source.surfaces[lod.surface];
            let [n, t, c] = [lod.normal_weight, lod.uv_weight, lod.color_weight];
            let weights = [n, n, n, t, t, c, c, c];
            let input = MeshletLodInput {
                mesh: MeshletInput {
                    positions: &ready.positions,
                    indices: &own.indices,
                },
                attributes: Some(VertexAttributes {
                    values: &ready.attributes,
                    weights: &weights[..own.attributes()],
                }),
                locks: ready.locks.as_ref(),
            };
            let triangles = source.scene.surfaces[lod.surface].triangles;
            let options = MeshletLodOptions {
                keep_area: lod.grow,
                ..options
            };
            let built = self
                .runtime
                .build_meshlet_lod(&self.queue, input, triangles, options);
            let built = built.with_context(|| label(source, lod.surface))?;
            validate_hierarchy(&built.hierarchy).with_context(|| label(source, lod.surface))?;

            let originals = Originals {
                vertices: &own.vertices,
                colors: own.colors.as_ref(),
                count: own.vertex_count,
            };
            self.with_grown(batches.step()?, originals, built)
                .with_context(|| label(source, lod.surface))
        });
        let lods = lods.collect::<Result<_>>()?;
        batches.submit()?;
        Ok(lods)
    }

    /// Associates the meshlets with their vertex data.
    ///
    /// If leaves grew or the surface has vertex colours, this records commands to copy
    /// the data into a single buffer. Submit `encoder` before using the result.
    pub(super) fn with_grown(
        &self,
        encoder: &mut w::CommandEncoder,
        originals: Originals,
        meshlets: MeshletLod,
    ) -> Result<GpuLod> {
        let first = originals.count;
        let count = meshlets.grown_count;
        let total = first.checked_add(count).context("too many vertices")?;
        let mut vertices = originals.vertices.clone();
        let bytes = |n: u32| u64::from(n) * size_of::<Vertex>() as u64;
        let color_bytes = |n: u32| u64::from(n) * size_of::<Vec3>() as u64;

        // Colours follow the last vertex.
        let mut first_color = None;
        if count > 0 || originals.colors.is_some() {
            let colors = originals.colors.map_or(0, |_| color_bytes(total));
            vertices = self.output(bytes(total) + colors)?;
            encoder.copy_buffer_to_buffer(originals.vertices, 0, &vertices, 0, bytes(first));
        }
        if let Some(colors) = originals.colors {
            let start = bytes(total);
            encoder.copy_buffer_to_buffer(colors, 0, &vertices, start, color_bytes(first));
            first_color = Some(u32::try_from(start / 4).context("too many vertices")?);
        }
        if count > 0 {
            let params = SplitParams {
                width: self.width(count),
                count,
                first,
                colors: first_color.unwrap_or(0),
                ..Default::default()
            };
            let entries = [
                (9, meshlets.grown.as_entire_binding()),
                (10, vertices.as_entire_binding()),
            ];
            self.dispatch(encoder, &self.import().lod.grow, &params, count, &entries);
        }
        Ok(GpuLod {
            vertices,
            vertex_count: total,
            first_color,
            meshlets: Arc::new(meshlets),
        })
    }

    /// Separates positions from normals, texture coordinates and colours before simplification.
    fn split(&self, encoder: &mut w::CommandEncoder, surface: &GpuSurface) -> Result<Prepared> {
        let count = surface.vertex_count;
        let positions = self.output(u64::from(count) * 16)?;
        let attributes = self.output(u64::from(count) * 4 * surface.attributes() as u64)?;
        let params = SplitParams {
            width: self.width(count),
            count,
            colors: u32::from(surface.colors.is_some()),
            ..Default::default()
        };
        let colors = surface.colors.as_ref().unwrap_or(&self.empty);
        let entries = [
            (1, surface.vertices.as_entire_binding()),
            (2, positions.as_entire_binding()),
            (3, attributes.as_entire_binding()),
            (11, colors.as_entire_binding()),
        ];
        self.dispatch(encoder, &self.import().lod.split, &params, count, &entries);
        Ok(Prepared {
            positions,
            attributes,
            locks: None,
        })
    }

    /// Locks shared vertices so simplification cannot open gaps between surfaces.
    fn lock(
        &self,
        batches: &mut Batches,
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
        let encoder = batches.step()?;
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
        self.dispatch(encoder, &self.import().lod.join, &params, total, &entries);

        // All surfaces must claim their positions before we lock positions with multiple owners.
        let owners = self.output(u64::from(total) * 8)?;
        let places = (4, places.as_entire_binding());
        let owners = (5, owners.as_entire_binding());
        for (params, _) in &jobs {
            let entries = [places.clone(), owners.clone()];
            let encoder = batches.step()?;
            self.dispatch(
                encoder,
                &self.import().lod.claim,
                params,
                params.count,
                &entries,
            );
        }
        for (params, locks) in &jobs {
            let entries = [
                places.clone(),
                owners.clone(),
                (6, locks.as_entire_binding()),
            ];
            let encoder = batches.step()?;
            self.dispatch(
                encoder,
                &self.import().lod.lock,
                params,
                params.count,
                &entries,
            );
        }
        Ok(())
    }
}

impl GpuSurface {
    /// Number of values per vertex besides position, including three for RGB when present.
    fn attributes(&self) -> usize {
        if self.colors.is_some() { 8 } else { 5 }
    }
}

fn label(source: &GpuSource, surface: usize) -> String {
    let name = source.scene.surfaces[surface].name.as_deref();
    format!(
        "building meshlets for {}",
        lodlets::model::label("surface", surface, name)
    )
}
