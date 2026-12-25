//! Prepares baked models for drawing, and loads their voxels when they are needed.
use super::{
    gpu::Formats,
    model::{DrawModel, Pipelines, Programs},
    streamer::{Settings, Spawn, Stats, Streamer, Wants},
    voxels::Voxels,
};
use crate::{GpuModel, ModelBaker, ModelFile, ModelLayout, ModelUpload};
use anyhow::{Context, Result, anyhow};
use std::sync::{Arc, OnceLock};
use wgpu as w;

/// A baked model, loaded from a file or already on the GPU.
pub enum Source {
    File(ModelFile),
    Gpu(GpuModel),
}

impl Source {
    pub fn layout(&self) -> &ModelLayout {
        match self {
            Self::File(file) => file.layout(),
            Self::Gpu(model) => &model.layout,
        }
    }
}

/// Prepares models that share one memory budget for voxels. Threads can share it.
pub struct Loader {
    formats: Formats,
    programs: Programs,
    pipelines: OnceLock<Arc<Pipelines>>,
    baker: OnceLock<Result<ModelBaker, String>>,
    streamer: Streamer,
}

/// A model on its way to the GPU.
pub struct Loading {
    model: Arc<DrawModel>,
    /// Meshlets from files must be unpacked before drawing. Other models skip this step.
    upload: Option<Box<ModelUpload>>,
}

impl Loader {
    /// Nothing is compiled until the first model starts loading.
    ///
    /// `spawn` runs background work, such as reading voxels from files. Pass `None` to start a
    /// thread for each job.
    pub fn new(formats: Formats, programs: Programs, spawn: Option<Spawn>) -> Self {
        Self {
            formats,
            programs,
            pipelines: OnceLock::new(),
            baker: OnceLock::new(),
            streamer: Streamer::new(spawn),
        }
    }

    /// Returns `None` until the first call of [`Self::start`] has compiled them.
    pub fn pipelines(&self) -> Option<&Arc<Pipelines>> {
        self.pipelines.get()
    }

    /// GPU memory for the voxels of all models, including those being loaded. Leaves out free space
    /// in the buffers that they share.
    pub fn voxel_bytes(&self) -> u64 {
        self.streamer.bytes()
    }

    /// Starts loading a model. This can take a while, so call it from a background thread.
    /// Always pass the same device.
    ///
    /// A model from a file starts with its coarsest voxels. [`Self::update`] loads the others
    /// when a camera needs them.
    ///
    /// Returns an error if the model doesn't suit the device.
    pub fn start(
        &self,
        source: &Source,
        (device, queue): (&w::Device, &w::Queue),
    ) -> Result<Loading> {
        let pipelines = self.pipelines.get_or_init(|| {
            let (formats, programs) = (self.formats.clone(), self.programs.clone());
            Pipelines::new(device, formats, programs).into()
        });
        let prepare = |model: &GpuModel, voxels: &[Option<Voxels>]| {
            let shared = (device, queue);
            let model = DrawModel::new(shared, pipelines, &self.streamer, (model, voxels));
            model.map(Arc::new)
        };
        let file = match source {
            Source::Gpu(model) => {
                let voxels = model.voxels.iter();
                let voxels = voxels.map(|v| v.as_ref().map(Voxels::Loaded));
                return Ok(Loading {
                    model: prepare(model, &voxels.collect::<Vec<_>>())?,
                    upload: None,
                });
            }
            Source::File(file) => file,
        };
        let voxels = file.voxels().iter();
        let voxels = voxels.map(|v| v.as_ref().map(Voxels::Stored));
        let voxels: Vec<_> = voxels.collect();
        let layout = file.layout();
        if layout.lods.is_empty() {
            // Without meshlets there is nothing to unpack, which saves compiling the baker.
            let model = GpuModel {
                lods: vec![],
                tables: vec![],
                voxels: vec![None; layout.parts.len()],
                textures: vec![None; file.images().len()],
                layout: layout.clone(),
            };
            return Ok(Loading {
                model: prepare(&model, &voxels)?,
                upload: None,
            });
        }

        let baker = self
            .baker
            .get_or_init(|| ModelBaker::new(device, queue).map_err(|error| format!("{error:#}")));
        let baker = baker.as_ref().map_err(|e| anyhow!("{e}"))?;
        let upload = baker.upload_with(file, vec![None; layout.parts.len()])?;
        let model = upload.model().context("the upload has no model")?;
        Ok(Loading {
            model: prepare(model, &voxels)?,
            upload: Some(upload.into()),
        })
    }

    /// Loads and drops voxels according to what the cameras want. Call this once per frame,
    /// after [`Renderer::collect`](super::Renderer::collect) and before preparing any camera.
    /// Pass the renderer's [`wants`](super::Renderer::wants).
    pub fn update(&self, device: &w::Device, wants: &mut Wants, settings: &Settings) -> Stats {
        // Without pipelines there are no models.
        let pipelines = self.pipelines.get();
        pipelines.map_or_else(Stats::default, |pipelines| {
            let pipelines = &pipelines.voxels;
            self.streamer.update(device, pipelines, wants, settings)
        })
    }
}

impl Loading {
    /// Continues the upload without waiting. Returns the model once it can be drawn, and in
    /// every later call. After an error, the model can't be loaded this way anymore.
    pub fn advance(&mut self) -> Result<Option<Arc<DrawModel>>> {
        if let Some(upload) = &mut self.upload {
            if upload.advance()?.is_none() {
                return Ok(None);
            }
            self.upload = None;
        }
        Ok(Some(self.model.clone()))
    }
}
