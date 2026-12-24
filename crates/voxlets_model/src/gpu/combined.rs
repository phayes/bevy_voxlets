//! Bakes meshlets and voxels together, saves them and loads them again.
use super::*;
use crate::{Image, ModelConfig, ModelLayout, ModelPlan, gpu::file::FileLod};
use pecania::workgroup::gpu::{EncodedMeshlets, MeshletLists, MeshletLod};
use voxlets_bake::{GpuBaker, GpuVoxels, Settings};

/// Meshlets for one surface, at every level of detail.
#[derive(Clone, Debug)]
pub struct GpuLod {
    /// Tightly packed [`Vertex`] values. Meshlets refer to these.
    pub vertices: w::Buffer,
    pub vertex_count: u32,
    /// To draw these, use the groups in [`GpuTables`] instead of the groups and nodes here.
    /// The errors here don't allow for lost surface area.
    pub meshlets: Arc<MeshletLod>,
}

/// The tables for choosing which meshlets to draw. They never pick triangles that keep less
/// of the surface than the settings allow.
#[derive(Clone, Debug)]
pub struct GpuTables {
    /// One [`MeshletGroup`](pecania::workgroup::MeshletGroup) per group.
    pub groups: w::Buffer,
    /// The number of each group, starting with the one with the largest error. A view needs
    /// to test only the first [`MeshletLimits::groups`].
    pub order: w::Buffer,
    pub limits: Arc<MeshletLimits>,
}

/// A combined model in GPU buffers, ready to draw.
#[derive(Clone, Debug)]
pub struct GpuModel {
    /// The parts and where they go. Its numbers refer to the lists below.
    pub layout: ModelLayout,
    /// In the order of [`ModelLayout::lods`].
    pub lods: Vec<GpuLod>,
    /// In the order of [`ModelLayout::meshes`].
    pub tables: Vec<GpuTables>,
    /// Voxels for each part that uses them, in model space.
    pub voxels: Vec<Option<GpuVoxels>>,
    /// The textures that meshlets use, in the positions that materials refer to.
    pub textures: Vec<Option<w::TextureView>>,
}

/// Bakes, saves and loads combined models. Create one and reuse it, because it compiles
/// shaders.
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

    /// Prepares models for this baker.
    pub fn importer(&self) -> &Importer {
        &self.importer
    }

    /// Returns whether bakes trace rays in hardware.
    pub fn uses_ray_tracing(&self) -> bool {
        self.voxels.uses_ray_tracing()
    }

    /// Builds the meshlets and voxels that the plan asks for. The plan must come from the
    /// same settings and from the scene in `source`, which must come from
    /// [`ModelBaker::importer`].
    ///
    /// This waits for the GPU many times. Inside an app, call it on a background thread.
    ///
    /// Don't bake with DirectX 12 on an NVIDIA GPU yet, because the meshlets can be damaged
    /// without an error. Use Vulkan there.
    pub fn bake(
        &self,
        source: &GpuSource,
        plan: &ModelPlan,
        config: &ModelConfig,
    ) -> Result<GpuModel> {
        config.validate()?;
        let layout = ModelLayout::new(source.scene.clone(), plan.parts.clone())?;
        let shared = &self.importer.0;
        let lods: Vec<_> = shared
            .lods(source, &layout, &config.meshlets)?
            .into_iter()
            .zip(&layout.lods)
            .map(|(meshlets, lod)| GpuLod {
                vertices: source.surfaces[lod.surface].vertices.clone(),
                vertex_count: source.surfaces[lod.surface].vertex_count,
                meshlets: Arc::new(meshlets),
            })
            .collect();

        let voxels = layout.parts.iter().map(|part| {
            if !part.policy.uses.voxlets() {
                return Ok(None);
            }
            let scene = self.importer.scene(&self.voxels, source, part, config)?;
            let settings = Settings {
                fit: part.policy.fit,
                samples: config.voxlets.samples_per_axis,
                seed: config.voxlets.seed,
            };
            let job = self.voxels.start(&scene, &config.voxlets.edges, settings)?;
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

    /// Compresses the meshlets and copies everything back to the CPU to save it.
    /// `fingerprint` identifies the model and settings.
    ///
    /// This waits for the GPU. Call it on a background thread if an app is drawing.
    ///
    /// Textures become ordinary images with 8 bits per channel.
    pub fn read(&self, model: &GpuModel, fingerprint: [u8; 16]) -> Result<ModelFile> {
        let shared = &self.importer.0;
        let device = &shared.device;
        let layout = &model.layout;
        let sizes = model.textures.iter().flatten().map(|view| {
            let texture = view.texture();
            [texture.width(), texture.height()]
        });
        file::check_images(sizes)?;

        // Copy the vertices of each surface once.
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut vertices = std::collections::BTreeMap::new();
        for (lod, info) in model.lods.iter().zip(&layout.lods) {
            vertices
                .entry(info.surface)
                .or_insert_with(|| Readback::record(device, &mut encoder, &lod.vertices));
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
        let lods = model.lods.iter().zip(encoded).map(|(lod, copies)| {
            let [table, stream] = copies;
            Ok(FileLod {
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
        let voxels = voxels
            .into_iter()
            .map(|copy| copy.map(|c| c.wait(fingerprint)).transpose());
        ModelFile::new(
            fingerprint,
            layout.clone(),
            vertices.collect::<Result<_>>()?,
            lods.collect::<Result<_>>()?,
            voxels.collect::<Result<_>>()?,
            images.collect::<Result<_>>()?,
        )
    }

    /// Starts loading a saved model. Call [`ModelUpload::advance`] each frame to continue,
    /// or [`ModelUpload::finish`] to wait for the result.
    ///
    /// This doesn't wait for the GPU, but copying a large model can take several
    /// milliseconds. Call it from a background thread to avoid a pause while drawing.
    pub fn upload(&self, file: &ModelFile) -> Result<ModelUpload> {
        self.upload_without(file, &vec![0; file.voxels().len()])
    }

    /// Like [`ModelBaker::upload`], but leaves out some of the finest voxels to save memory.
    /// `skip` has the number of levels to leave out for each part, finest first. A part that
    /// loses every level has no voxels in the result.
    ///
    /// Returns an error if `skip` doesn't have one number for each part.
    pub fn upload_without(&self, file: &ModelFile, skip: &[usize]) -> Result<ModelUpload> {
        ensure!(
            skip.len() == file.voxels().len(),
            "there are {} parts, but {} numbers of levels to leave out",
            file.voxels().len(),
            skip.len()
        );
        let shared = &self.importer.0;
        let device = &shared.device;
        let layout = file.layout();
        let mut encoder = device.create_command_encoder(&Default::default());
        let damaged = shared.table(&[0u32])?;

        let mut vertices = std::collections::BTreeMap::new();
        for (&surface, list) in file.vertices() {
            vertices.insert(surface, (shared.table(list)?, list.len() as u32));
        }
        let lods = file.lods().iter().zip(&layout.lods).map(|(lod, info)| {
            let (vertices, vertex_count) = vertices[&info.surface].clone();
            let meshlets = shared.unpack(&mut encoder, lod, vertex_count, &damaged)?;
            Ok(GpuLod {
                vertices,
                vertex_count,
                meshlets: Arc::new(meshlets),
            })
        });
        let lods = lods.collect::<Result<Vec<_>>>()?;
        let report = Readback::record(device, &mut encoder, &damaged);
        let submission = shared.submit(encoder)?;

        // Upload only the images that exist, then put them back in their places.
        let images = file.images().iter().flatten();
        let mut views = shared.shrink.upload(shared, images)?.into_iter();
        let textures = file.images().iter();
        let textures = textures.map(|i| i.as_ref().and_then(|_| views.next()));
        let voxels = file.voxels().iter().zip(skip).map(|(voxels, &skip)| {
            let voxels = voxels.as_ref().filter(|v| skip < v.levels().len());
            voxels
                .map(|v| GpuVoxels::upload(&self.voxels, v, skip))
                .transpose()
        });
        Ok(ModelUpload {
            device: device.clone(),
            submission,
            report,
            model: Some(GpuModel {
                tables: shared.tables(layout, &lods)?,
                layout: layout.clone(),
                textures: textures.collect(),
                voxels: voxels.collect::<Result<_>>()?,
                lods,
            }),
        })
    }
}

/// A saved model on its way to the GPU. Dropping it cancels the work.
pub struct ModelUpload {
    device: w::Device,
    /// The commands that unpack the meshlets.
    submission: w::SubmissionIndex,
    /// How many meshlets couldn't be unpacked.
    report: Readback,
    model: Option<GpuModel>,
}

impl ModelUpload {
    /// Returns the model before it is ready, for work such as creating bind groups. Don't
    /// draw it until [`ModelUpload::advance`] has returned it, because its meshlets may
    /// still be missing or damaged. `None` once it has been returned.
    pub fn model(&self) -> Option<&GpuModel> {
        self.model.as_ref()
    }

    /// Continues without waiting for the GPU. Returns `None` until the model is ready, then
    /// the model once.
    ///
    /// Returns an error if the meshlets are damaged.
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

    /// Waits for the model. Call this on a background thread if an app is drawing.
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
    /// Uploads a table. An empty one still gets a row, because the GPU can't bind an empty
    /// buffer.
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
            Ok(GpuTables {
                groups: self.table(&tables.groups)?,
                order: self.table(&tables.order)?,
                limits: tables.limits.into(),
            })
        });
        meshes.collect()
    }

    /// Records unpacking meshlets and adding the number of broken ones to `damaged`.
    fn unpack(
        &self,
        encoder: &mut w::CommandEncoder,
        lod: &FileLod,
        vertex_count: u32,
        damaged: &w::Buffer,
    ) -> Result<MeshletLod> {
        let hierarchy = &lod.hierarchy;
        let count = hierarchy.meshlets.len() as u32;
        let [vertices, triangles] = lod.lengths();
        let result = MeshletLod {
            meshlets: self.table(&hierarchy.meshlets)?,
            bounds: self.table(&hierarchy.bounds)?,
            groups: self.table(&hierarchy.groups)?,
            nodes: self.table(&hierarchy.nodes)?,
            vertices: self.output(vertices * 4)?,
            triangles: self.output(triangles * 4)?,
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
        self.dispatch(encoder, &self.unpacked, &params, count, &entries);
        Ok(result)
    }
}

impl Image {
    /// Removes the opacity.
    fn make_opaque(&mut self) {
        let opacity = self.rgba.iter_mut().skip(3).step_by(4);
        opacity.for_each(|a| *a = 255);
    }
}
