//! Bake combined models on the GPU and transfer them to and from saved model files.
use super::*;
use crate::meshlets::{GpuTables, MeshletTables};
use crate::voxels::bake::{GpuBaker, GpuVoxels, Settings};
use crate::{ModelConfig, ModelLayout, ModelPlan, gpu::lods::Originals};
use lodlets::{
    ModelFile, StoredVoxels,
    file::{self, FileLod, GrownVertex},
};
use pecania::workgroup::gpu::{EncodedMeshlets, MeshletLists, MeshletLod};

/// Meshlets for one surface, at every level of detail.
#[derive(Clone, Debug)]
pub struct GpuLod {
    /// Tightly packed [`Vertex`] values indexed by the meshlets. The surface's own vertices come
    /// first, followed by vertices added by [`Policy::grow`](lodlets::Policy::grow). Optional
    /// RGB values follow all vertices in the same order.
    pub vertices: w::Buffer,
    /// Number of vertices, including those that were added.
    pub vertex_count: u32,
    /// Offset of the first colour in `vertices`, measured in `f32` values. Each vertex has
    /// three consecutive values in linear RGB order. `None` means there are no vertex colours.
    pub first_color: Option<u32>,
    /// Use [`GpuTables`] to select meshlets for drawing. The groups and nodes here ignore
    /// the minimum surface area each part must keep.
    pub meshlets: Arc<MeshletLod>,
}

impl GpuLod {
    /// The culling box of all meshlets, including vertices added during simplification.
    pub fn bounds(&self) -> (glam::Vec3, glam::Vec3) {
        crate::meshlets::meshes::meshlet_bounds(&self.meshlets)
    }
}

/// A combined model in GPU buffers, ready to draw.
#[derive(Clone, Debug)]
pub struct GpuModel {
    /// Parts, placements and indices into this model's lists.
    pub layout: ModelLayout,
    /// In the order of [`ModelLayout::lods`].
    pub lods: Vec<GpuLod>,
    /// In the order of [`ModelLayout::meshes`].
    pub tables: Vec<GpuTables>,
    /// Model-space voxels in part order. `None` if the part has none.
    pub voxels: Vec<Option<GpuVoxels>>,
    /// Texture views indexed by material texture slots. Unused slots contain `None`.
    pub textures: Vec<Option<w::TextureView>>,
}

/// Bakes and uploads combined models. Reuse the baker to avoid recompiling shaders.
#[derive(Clone)]
pub struct ModelBaker {
    importer: Importer,
    voxels: GpuBaker,
}

impl ModelBaker {
    /// Uses this device and queue for all work. Pass a device with ray queries enabled to
    /// trace rays in hardware.
    ///
    /// Returns an error if the device was created with compute limits below wgpu's defaults.
    pub fn new(device: &w::Device, queue: &w::Queue) -> Result<Self> {
        Ok(Self {
            importer: Importer::new(device, queue)?,
            voxels: GpuBaker::new(device, queue)?,
        })
    }

    /// Use this importer to prepare the source for [`Self::bake`].
    pub fn importer(&self) -> &Importer {
        &self.importer
    }

    /// Returns whether bakes trace rays in hardware.
    pub fn uses_ray_tracing(&self) -> bool {
        self.voxels.uses_ray_tracing()
    }

    /// Builds the meshlets and voxels specified by `plan`. Prepare `source` with this
    /// baker's [`Self::importer`] and create the plan from `source.scene` and `config`.
    /// Invalid settings, an invalid layout or a failed GPU bake return an error. So does a
    /// material in [`ModelConfig::keep_uvs`] that was imported without
    /// [`Material::keep_uvs`].
    ///
    /// This waits for the GPU many times. Inside an app, call it on a background thread.
    pub fn bake(
        &self,
        source: &GpuSource,
        plan: &ModelPlan,
        config: &ModelConfig,
    ) -> Result<GpuModel> {
        config.validate()?;
        for material in &source.scene.materials {
            let name = material.name.as_deref().unwrap_or_default();
            ensure!(
                material.keep_uvs || !config.keep_uvs.contains(name),
                "the settings keep texture coordinates for the material \"{name}\", but the \
                 model was imported without them. Load the file with the same settings, or \
                 set the material's keep_uvs"
            );
        }
        ensure!(
            plan.parts.iter().all(|part| !part.placements.is_empty()),
            "a part has no placements"
        );
        let layout = ModelLayout::new(source.scene.clone(), plan.parts.clone())?;
        let shared = &self.importer.0;
        let lods = shared.lods(source, &layout, &config.meshlets)?;

        let voxels = layout.parts.iter().map(|part| {
            if !part.policy.lod.own.voxlets() {
                return Ok(None);
            }
            let scene = self.importer.scene(&self.voxels, source, part, config)?;
            let settings = Settings {
                fit: part.policy.fit,
                samples: config.voxlets.samples_per_axis,
                seed: config.voxlets.seed,
                solid: part.policy.solid,
                keep_filled: part.policy.keep_filled,
            };
            let edges = config.edges(part.set.as_deref());
            let job = self.voxels.start(&scene, edges, settings)?;
            job.finish().map(Some)
        });
        let voxels = voxels.collect::<Result<_>>()?;

        let used = layout.used_textures();
        let textures = source.textures.iter().zip(used);
        Ok(GpuModel {
            tables: shared.tables(&layout, &lods)?,
            textures: textures.map(|(t, used)| used.then(|| t.clone())).collect(),
            layout,
            lods,
            voxels,
        })
    }

    /// Copies the model to the CPU for saving, with compressed meshlets and 8-bit
    /// texture channels. Pass a `fingerprint` identifying both the model and its settings.
    ///
    /// This waits for the GPU. Call it on a background thread if an app is drawing.
    ///
    /// Returns an error if images exceed file limits or GPU conversion or readback fails.
    pub fn read(&self, model: &GpuModel, fingerprint: [u8; 16]) -> Result<ModelFile> {
        let shared = &self.importer.0;
        let device = &shared.device;
        let layout = &model.layout;
        let sizes = model.textures.iter().flatten().map(|view| {
            let texture = view.texture();
            [texture.width(), texture.height()]
        });
        file::check_images(sizes)?;

        // Copy the vertices of each surface once, and those that were added for every use.
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut copy = |buffer: &w::Buffer, start: u64, size: u64| {
            Readback::record_with(device, &mut encoder, size, |encoder, staging| {
                encoder.copy_buffer_to_buffer(buffer, start, staging, 0, size);
            })
        };
        let mut vertices = std::collections::BTreeMap::new();
        let mut colors = std::collections::BTreeMap::new();
        let mut grown = vec![];
        for (lod, info) in model.lods.iter().zip(&layout.lods) {
            let added = lod.meshlets.grown_count;
            let originals = lod.vertex_count.checked_sub(added);
            let originals = originals.context("a mesh has the wrong number of vertices")?;
            let bytes = |size: usize| u64::from(originals) * size as u64;
            vertices
                .entry(info.surface)
                .or_insert_with(|| copy(&lod.vertices, 0, bytes(size_of::<Vertex>())));
            if let Some(first) = lod.first_color {
                let start = u64::from(first) * 4;
                colors
                    .entry(info.surface)
                    .or_insert_with(|| copy(&lod.vertices, start, bytes(size_of::<Vec3>())));
            }
            let bytes = u64::from(added) * size_of::<GrownVertex>() as u64;
            grown.push((added > 0).then(|| copy(&lod.meshlets.grown, 0, bytes)));
        }
        let mut encoded = vec![];
        for lod in &model.lods {
            let lists = MeshletLists {
                meshlets: &lod.meshlets.meshlets,
                vertices: &lod.meshlets.vertices,
                triangles: &lod.meshlets.triangles,
            };
            let count = lod.meshlets.hierarchy.meshlets.len() as u32;
            let EncodedMeshlets { table, stream } =
                shared
                    .runtime
                    .encode_meshlets(&shared.queue, lists, count)?;
            encoded.push([table, stream].map(|b| Readback::record(device, &mut encoder, &b)));
        }
        let pictures = model.textures.iter().enumerate().map(|(i, view)| {
            let view = view.as_ref();
            view.map(|v| {
                shared
                    .shrink
                    .read(shared, &mut encoder, v, layout.is_color(i))
            })
            .transpose()
        });
        let pictures = pictures.collect::<Result<Vec<_>>>()?;
        let voxels = model.voxels.iter().map(|v| {
            let v = v.as_ref();
            v.map(|v| v.record_copy(device, &mut encoder))
        });
        let voxels: Vec<_> = voxels.collect();
        wait_for(device, &shared.submit(encoder)?)?;

        let vertices = vertices
            .into_iter()
            .map(|(surface, copy)| Ok((surface, copy.wait()?)));
        let colors = colors
            .into_iter()
            .map(|(surface, copy)| Ok((surface, copy.wait()?)));
        let copies = encoded.into_iter().zip(grown);
        let lods = model.lods.iter().zip(copies).map(|(lod, copies)| {
            let ([table, stream], grown) = copies;
            Ok(FileLod {
                grown: grown.map_or(Ok(vec![]), |copy| copy.wait())?,
                hierarchy: lod.meshlets.hierarchy.clone(),
                table: table.wait()?,
                stream: stream.wait()?,
            })
        });
        let images = pictures.into_iter().enumerate().map(|(i, picture)| {
            let mut image = picture.map(|p| p.wait()).transpose()?;
            if let Some(image) = &mut image
                && layout.is_color(i)
                && !layout.is_masked(i)
            {
                image.make_opaque();
            }
            Ok(image)
        });
        let voxels = voxels.into_iter().zip(&layout.parts).map(|(copy, part)| {
            let voxels = copy.map(|copy| copy.wait(fingerprint)).transpose()?;
            Ok(voxels.map(|v| StoredVoxels::new(&v, part.policy.compact)))
        });
        ModelFile::new(
            fingerprint,
            layout.clone(),
            vertices.collect::<Result<_>>()?,
            colors.collect::<Result<_>>()?,
            lods.collect::<Result<_>>()?,
            voxels.collect::<Result<_>>()?,
            images.collect::<Result<_>>()?,
        )
    }

    /// Starts loading a saved model with all of its voxels. Call [`ModelUpload::advance`] each
    /// frame to continue, or [`ModelUpload::finish`] to wait for the result. To load voxels
    /// only when they are needed, use a [`Loader`](crate::draw::Loader) instead.
    ///
    /// This doesn't wait for the GPU, but copying a large model can take several
    /// milliseconds. Call it from a background thread to avoid a pause while drawing.
    ///
    /// Returns an error if some voxels haven't been read from the file, or were saved with
    /// [`Policy::compact`](lodlets::Policy::compact).
    pub fn upload(&self, file: &ModelFile) -> Result<ModelUpload> {
        let voxels = file.voxels().iter().map(|voxels| {
            let Some(voxels) = voxels else {
                return Ok(None);
            };
            let voxels = voxels.voxels();
            let voxels = voxels.context("some voxels are compact or haven't been loaded")?;
            GpuVoxels::upload(&self.voxels, &voxels).map(Some)
        });
        let voxels = voxels.collect::<Result<_>>()?;
        self.importer.upload_with(file, voxels)
    }
}

impl Importer {
    /// Starts loading everything but the voxels. The result has the ones passed here.
    pub(crate) fn upload_with(
        &self,
        file: &ModelFile,
        voxels: Vec<Option<GpuVoxels>>,
    ) -> Result<ModelUpload> {
        let shared = &self.0;
        let device = &shared.device;
        let layout = file.layout();
        let mut batches = Batches::new(shared);
        let damaged = shared.table(&[0u32])?;

        let mut vertices = std::collections::BTreeMap::new();
        for (&surface, list) in file.vertices() {
            let colors = file.colors().get(&surface);
            let colors = colors.map(|list| shared.table(list)).transpose()?;
            vertices.insert(surface, (shared.table(list)?, colors, list.len() as u32));
        }
        let lods = file.lods().iter().zip(&layout.lods).map(|(lod, info)| {
            let (vertices, colors, count) = &vertices[&info.surface];
            let originals = Originals {
                vertices,
                colors: colors.as_ref(),
                count: *count,
            };
            let meshlets = shared.unpack(batches.step()?, lod, *count, &damaged)?;
            shared.with_grown(batches.step()?, originals, meshlets)
        });
        let lods = lods.collect::<Result<Vec<_>>>()?;
        let report = Readback::record(device, batches.step()?, &damaged);
        let submission = batches.submit()?;

        // Preserve empty slots so material texture indices stay valid.
        let images = file.images().iter().flatten();
        let mut views = shared.shrink.upload(shared, images)?.into_iter();
        let textures = file.images().iter();
        let textures = textures.map(|i| i.as_ref().and_then(|_| views.next()));
        Ok(ModelUpload {
            device: device.clone(),
            submission,
            report,
            model: Some(GpuModel {
                tables: shared.tables(layout, &lods)?,
                layout: layout.clone(),
                textures: textures.collect(),
                voxels,
                lods,
            }),
        })
    }
}

/// A saved model being uploaded to the GPU. Dropping this discards the pending result.
pub struct ModelUpload {
    device: w::Device,
    /// The commands that unpack the meshlets.
    submission: w::SubmissionIndex,
    /// How many meshlets couldn't be unpacked.
    report: Readback,
    model: Option<GpuModel>,
}

impl ModelUpload {
    /// Borrow the pending model to prepare bind groups. Meshlets may be missing or damaged,
    /// so wait for [`Self::advance`] or [`Self::finish`] to return the model before drawing.
    /// Returns `None` after the model is taken or rejected for damaged meshlets.
    pub fn model(&self) -> Option<&GpuModel> {
        self.model.as_ref()
    }

    /// Polls without waiting. Returns `None` while loading and `Some(model)` once ready.
    ///
    /// Returns an error for damaged meshlets, GPU failures or calls after completion.
    pub fn advance(&mut self) -> Result<Option<GpuModel>> {
        ensure!(
            self.model.is_some(),
            "this model has already been loaded, or loading it failed"
        );
        self.device.poll(w::PollType::Poll)?;
        let Some(damaged) = self.report.take::<u32>()? else {
            return Ok(None);
        };
        let model = self.model.take();
        ensure!(damaged[0] == 0, "{} meshlets are damaged", damaged[0]);
        Ok(model)
    }

    /// Waits for the model and reports the same errors as [`Self::advance`].
    /// Call this on a background thread while drawing.
    pub fn finish(mut self) -> Result<GpuModel> {
        loop {
            if let Some(model) = self.advance()? {
                return Ok(model);
            }
            wait_for(&self.device, &self.submission)?;
        }
    }
}

impl Shared {
    /// Reserves at least one row on upload because a GPU binding cannot be empty.
    fn table<T: Pod>(&self, rows: &[T]) -> Result<w::Buffer> {
        let buffer = self.output((rows.len().max(1) * size_of::<T>()) as u64)?;
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(rows));
        Ok(buffer)
    }

    /// Makes the drawing tables for every entry in [`ModelLayout::meshes`].
    fn tables(&self, layout: &ModelLayout, lods: &[GpuLod]) -> Result<Vec<GpuTables>> {
        let meshes = layout.meshes.iter().map(|mesh| {
            let hierarchy = &lods[mesh.lod].meshlets.hierarchy;
            let tables = MeshletTables::from_valid(hierarchy, mesh.keep_area);
            GpuTables::upload(&tables, &self.device, &self.queue)
        });
        meshes.collect()
    }

    /// Records commands to decode meshlets and add the number that fail validation to `damaged`.
    /// Pass the number of vertices without those that were added.
    fn unpack(
        &self,
        encoder: &mut w::CommandEncoder,
        lod: &FileLod,
        originals: u32,
        damaged: &w::Buffer,
    ) -> Result<MeshletLod> {
        let hierarchy = &lod.hierarchy;
        let count = hierarchy.meshlets.len() as u32;
        let grown_count = u32::try_from(lod.grown.len())?;
        let vertex_count = originals.checked_add(grown_count);
        let vertex_count = vertex_count.context("too many vertices")?;
        let [vertices, triangles] = lod.lengths();
        let result = MeshletLod {
            meshlets: self.table(&hierarchy.meshlets)?,
            bounds: self.table(&hierarchy.bounds)?,
            groups: self.table(&hierarchy.groups)?,
            nodes: self.table(&hierarchy.nodes)?,
            vertices: self.output(vertices * 4)?,
            triangles: self.output(triangles * 4)?,
            grown: self.table(&lod.grown)?,
            grown_count,
            hierarchy: hierarchy.clone(),
        };
        let encoded = EncodedMeshlets {
            table: self.table(&lod.table)?,
            stream: self.table(&lod.stream)?,
        };
        let lists = MeshletLists {
            meshlets: &result.meshlets,
            vertices: &result.vertices,
            triangles: &result.triangles,
        };
        let pass = self.runtime.decode_meshlets(&encoded, lists, count)?;
        pass.encode(encoder);

        let params = [self.width(count), count, vertex_count, 0];
        let entries = [
            (1, &result.meshlets),
            (2, &result.vertices),
            (3, &result.triangles),
            (4, pass.reports()),
            (5, damaged),
        ];
        let entries = entries.map(|(k, buffer)| (k, buffer.as_entire_binding()));
        self.dispatch(encoder, self.unpacked(), &params, count, &entries);
        Ok(result)
    }
}
