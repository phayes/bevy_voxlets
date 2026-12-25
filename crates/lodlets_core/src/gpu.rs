//! What an app and the renderers pass to each other, and small helpers for buffers.
use crate::view::{PreviousUniform, ViewUniform};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use pollster::block_on;
use std::num::NonZeroU64;
use wgpu::{self as w, BufferUsages as U};

/// Bytes to bind for a view in this frame.
pub const VIEW: u64 = size_of::<ViewUniform>() as u64;
/// Bytes to bind for the camera in the last frame.
pub const PREVIOUS: u64 = size_of::<PreviousUniform>() as u64;

pub const READ: w::BufferBindingType = w::BufferBindingType::Storage { read_only: true };
pub const WRITE: w::BufferBindingType = w::BufferBindingType::Storage { read_only: false };

/// What cameras and shadow maps draw to.
#[derive(Clone, Debug)]
pub struct Formats {
    /// The colour targets of a camera, in the order of your pixel shaders' output locations.
    pub colors: Vec<w::TextureFormat>,
    /// Used by cameras and shadow maps. Depth is reversed, so it's 1 at the near plane and
    /// falls towards 0 with distance. Clear it to 0.
    pub depth: w::TextureFormat,
    /// Two numbers of your choice for your shaders, such as packed values that are the same
    /// for every surface. Meshlets and far meshes read them as `batch.words`, and voxels as
    /// `items[in.item].words`.
    pub words: [u32; 2],
}

impl Formats {
    /// Describes [`Self::colors`] for a render pipeline without blending.
    pub fn targets(&self) -> Vec<Option<w::ColorTargetState>> {
        let colors = self.colors.iter();
        colors.map(|&format| Some(format.into())).collect()
    }
}

/// Textures, buffers and samplers of your own. Your shader sees them in bind group 3.
///
/// The vertex shaders for meshlets and far meshes already read eight storage buffers, which is
/// wgpu's default limit. To show them one of yours as well, raise
/// [`max_storage_buffers_per_shader_stage`](w::Limits::max_storage_buffers_per_shader_stage)
/// or use a uniform buffer.
#[derive(Clone, Debug)]
pub struct Resources {
    pub layout: w::BindGroupLayout,
    /// Must match `layout` and have no dynamic offsets.
    pub group: w::BindGroup,
}

/// Buffers that describe the camera and its shadow maps, and the camera's depth so far.
#[derive(Clone, Copy)]
pub struct Targets<'a> {
    /// One [`ViewUniform`] for the camera and one for every shadow map, at offsets that you
    /// pass in [`Bindings`].
    pub view: &'a w::Buffer,
    /// The camera's [`PreviousUniform`].
    pub previous: &'a w::Buffer,
    /// A copy of the camera's depth buffer, because shaders can't read the one that they draw
    /// to. [`Canvas::copy_depth`] updates it.
    pub depth: &'a w::TextureView,
}

/// Where each view's data starts in the buffers of [`Targets`], in bytes.
#[derive(Clone, Copy)]
pub struct Bindings<'a> {
    /// The camera's entries in [`Targets::view`] and [`Targets::previous`].
    pub offsets: [u32; 2],
    /// The entry of each shadow map in [`Targets::view`], in the order of the views.
    pub lights: &'a [u32],
    /// Bind group 0 of materials that bring their own pipelines, for cameras and for shadow
    /// maps. It's bound with the offsets above. Only needed if there are such materials.
    pub materials: Option<[&'a w::BindGroup; 2]>,
}

/// What a renderer draws to.
pub trait Canvas {
    /// Starts a pass that keeps what is already there. Set the pass's viewport to the view's
    /// [`Camera::viewport`](crate::view::Camera::viewport). View 0 is the camera, followed by
    /// its shadow maps. Can be called several times for each view.
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, view: usize) -> w::RenderPass<'e>;

    /// Copies the camera's depth to [`Targets::depth`].
    fn copy_depth(&self, encoder: &mut w::CommandEncoder);

    /// Called after each step of a frame with the step's name. Write a timestamp here to see how
    /// long the GPU takes for each one.
    fn mark(&self, _encoder: &mut w::CommandEncoder, _done: &'static str) {}
}

/// What all cameras and shadow maps read about an object. Matches `Row` in `scene.wesl`.
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct Row {
    world: Mat4,
    inverse: Mat4,
    previous: Mat4,
    custom: [u32; 2],
    seed: u32,
    place: u32,
}
const _: () = assert!(size_of::<Row>() == 208);

impl Row {
    /// Pass where the object is and where it was in the last frame, the two numbers that the app
    /// chose for its shaders, and a number that varies the pattern of missing pixels.
    pub fn new(world: Mat4, previous: Mat4, custom: [u32; 2], seed: u32) -> Self {
        Self {
            world,
            inverse: world.inverse(),
            previous,
            custom,
            seed,
            place: 0,
        }
    }

    /// Sets where cameras remember the object's voxel sizes. Only objects with voxels need this.
    pub fn with_place(self, place: u32) -> Self {
        Self { place, ..self }
    }
}

/// Objects that all draw the same, so the CPU handles them as one. A list on the GPU has the
/// number of each one's [`Row`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crowd {
    /// Where they start in the list.
    pub first: u32,
    pub count: u32,
}

/// The most objects of a [`Crowd`] that one shader workgroup handles.
pub const SPREAD: u32 = 64;

impl Crowd {
    /// Splits the crowd into pieces for one workgroup each. Returns how many objects come before
    /// each piece too.
    pub fn split(self) -> impl Iterator<Item = (u32, Self)> {
        let starts = (0..self.count).step_by(SPREAD as usize);
        starts.map(move |start| {
            let own = Self {
                first: self.first + start,
                count: SPREAD.min(self.count - start),
            };
            (start, own)
        })
    }
}

/// Describes a buffer binding. Pass the bound size as `offset` for one with a dynamic offset.
pub fn buffer_entry(
    binding: u32,
    visibility: w::ShaderStages,
    ty: w::BufferBindingType,
    offset: Option<u64>,
) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Buffer {
            ty,
            has_dynamic_offset: offset.is_some(),
            min_binding_size: offset.and_then(NonZeroU64::new),
        },
        count: None,
    }
}

/// Binds a whole buffer to a number.
pub fn whole<'a>(&(binding, buffer): &(u32, &'a w::Buffer)) -> w::BindGroupEntry<'a> {
    w::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Binds the first `size` bytes of a buffer, for use with a dynamic offset.
pub fn range(buffer: &w::Buffer, size: u64) -> w::BindingResource<'_> {
    w::BindingResource::Buffer(w::BufferBinding {
        buffer,
        offset: 0,
        size: NonZeroU64::new(size),
    })
}

/// Maximum bytes a shader can read through one storage buffer binding.
pub fn binding_limit(device: &w::Device) -> u64 {
    let limits = device.limits();
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
}

/// Returns the largest buffer that a shader can use, or an error if `bytes` is more.
pub fn check(device: &w::Device, bytes: u64) -> Result<u64> {
    let most = binding_limit(device);
    ensure!(
        bytes <= most,
        "a list of what to draw needs {bytes} bytes, but this device allows {most}"
    );
    Ok(most)
}

/// A buffer that is replaced by a larger one when it's too small.
#[derive(Default)]
pub struct Growing(Option<w::Buffer>);

impl Growing {
    /// Allocated bytes, or zero before the first allocation.
    pub fn size(&self) -> u64 {
        self.0.as_ref().map_or(0, w::Buffer::size)
    }

    /// Reuses or replaces the buffer to fit at least `bytes`. Keep `usage` the same
    /// across calls. Returns an error if the requested size exceeds the binding limit.
    pub fn fit(&mut self, device: &w::Device, bytes: u64, usage: U) -> Result<w::Buffer> {
        if let Some(buffer) = self.0.as_ref().filter(|b| b.size() >= bytes) {
            return Ok(buffer.clone());
        }
        // Round up to a power of two only if the whole buffer can still be bound.
        let most = check(device, bytes)?;
        let size = bytes.max(256).next_power_of_two();
        let buffer = device.create_buffer(&w::BufferDescriptor {
            label: Some("LODlets meshlet lists"),
            size: if size > most { bytes } else { size },
            usage: usage | U::STORAGE,
            mapped_at_creation: false,
        });
        Ok(self.0.insert(buffer).clone())
    }
}

/// Return validation, memory and internal GPU errors through `Result`.
pub fn guarded<T>(device: &w::Device, run: impl FnOnce() -> Result<T>) -> Result<T> {
    use w::ErrorFilter::{Internal, OutOfMemory, Validation};
    let scopes = [Validation, OutOfMemory, Internal].map(|kind| device.push_error_scope(kind));
    let result = run();
    // Pop GPU error scopes in reverse order.
    let errors = scopes.into_iter().rev();
    let errors: Vec<_> = errors.filter_map(|scope| block_on(scope.pop())).collect();
    match errors.first() {
        Some(error) => Err(GpuError(error.to_string()).into()),
        None => result,
    }
}

/// A potentially temporary failure reported by the GPU or driver.
#[derive(Debug)]
pub struct GpuError(pub String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}
