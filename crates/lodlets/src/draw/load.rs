//! Prepares baked models for drawing.
use super::{
    gpu::{Formats, binding_limit},
    model::{DrawModel, Pipelines, Programs},
    voxels::{Memory, Sizes},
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
    /// Tracks voxel memory reservations across models.
    memory: Memory,
}

/// A model on its way to the GPU.
pub struct Loading {
    model: Arc<DrawModel>,
    /// File uploads must finish before drawing. Models already on the GPU skip this step.
    upload: Option<Box<ModelUpload>>,
}

impl Loader {
    /// Nothing is compiled until the first model starts loading.
    pub fn new(formats: Formats, programs: Programs) -> Self {
        Self {
            formats,
            programs,
            pipelines: OnceLock::new(),
            baker: OnceLock::new(),
            memory: Memory::default(),
        }
    }

    /// Returns `None` until the first call of [`Self::start`] has compiled them.
    pub fn pipelines(&self) -> Option<&Arc<Pipelines>> {
        self.pipelines.get()
    }

    /// Bytes reserved for the voxels of all models.
    pub fn voxel_bytes(&self) -> u64 {
        self.memory.bytes()
    }

    /// Starts loading a model. This can take a while, so call it from a background thread.
    /// Always pass the same device.
    ///
    /// Leaves out the finest voxels of a file if they don't fit in what is left of
    /// `voxel_bytes`. Returns an error if the model doesn't suit the device.
    pub fn start(
        &self,
        source: &Source,
        (device, queue): (&w::Device, &w::Queue),
        voxel_bytes: u64,
    ) -> Result<Loading> {
        let pipelines = self.pipelines.get_or_init(|| {
            let (formats, programs) = (self.formats.clone(), self.programs.clone());
            Pipelines::new(device, formats, programs).into()
        });
        let file = match source {
            Source::Gpu(model) => {
                let memory = self.memory.count(model.voxels.iter().flatten());
                return Ok(Loading {
                    model: DrawModel::new(device, pipelines, model, memory)?.into(),
                    upload: None,
                });
            }
            Source::File(file) => file,
        };
        let baker = self
            .baker
            .get_or_init(|| ModelBaker::new(device, queue).map_err(|error| format!("{error:#}")));
        let baker = baker.as_ref().map_err(|e| anyhow!("{e}"))?;

        // Leave out the finest voxels if there isn't enough memory for all of them.
        let parts = file.layout().parts.iter().zip(file.voxels());
        let sizes = parts.map(|(part, voxels)| {
            let levels = voxels.iter().flat_map(|v| v.levels());
            let size = |level: &voxlets::Level| {
                // A level following a finer one needs an extra four bytes per 64 cells.
                let own = level.byte_len() as u64;
                [own, own + u64::from(level.grid().cells() / 16)]
            };
            Sizes {
                levels: levels.map(size).collect(),
                only: !part.policy.uses.meshlets(),
            }
        });
        let sizes: Vec<_> = sizes.collect();
        let most = binding_limit(device);
        let room = self.memory.reserve(&sizes, voxel_bytes, most);
        let left_out: usize = room.skip.iter().sum();
        if left_out > 0 {
            tracing::warn!(
                "a LODlets model was loaded without some of its voxels, because they \
                 don't fit in memory ({left_out} levels left out)"
            );
        }

        let upload = baker.upload_without(file, &room.skip)?;
        let model = upload.model().context("the upload has no model")?;
        Ok(Loading {
            model: DrawModel::new(device, pipelines, model, room.reserved)?.into(),
            upload: Some(upload.into()),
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
