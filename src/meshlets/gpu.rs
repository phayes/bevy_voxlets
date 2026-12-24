//! Small helpers for buffers, bindings and GPU errors.
use anyhow::{Result, ensure};
use pollster::block_on;
use std::num::NonZeroU64;
use wgpu::{self as w, BufferUsages as U};

/// Bytes to bind for a view in this frame. They must start with `View` from `view.wesl`.
pub(super) const VIEW: u64 = 512;
/// Bytes to bind for the camera in the last frame, laid out as `Previous` in `view.wesl`.
pub(super) const PREVIOUS: u64 = 192;

pub(super) const READ: w::BufferBindingType = w::BufferBindingType::Storage { read_only: true };
pub(super) const WRITE: w::BufferBindingType = w::BufferBindingType::Storage { read_only: false };

/// Formats of what a camera draws to. Shadow maps use the same depth format.
#[derive(Clone, Copy, Debug)]
pub(super) struct Formats {
    /// Normals, motion vectors, surface properties and lighting pass.
    pub colors: [w::TextureFormat; 4],
    pub depth: w::TextureFormat,
    /// Two words that the built-in shaders write for every matte surface: its glow, then its
    /// other packed properties.
    pub surface: [u32; 2],
}

impl Formats {
    pub fn targets(&self) -> [Option<w::ColorTargetState>; 4] {
        self.colors.map(|format| Some(format.into()))
    }
}

/// Describes a buffer binding. Pass the bound size as `offset` for one with a dynamic offset.
pub(super) fn buffer_entry(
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
pub(super) fn whole<'a>(&(binding, buffer): &(u32, &'a w::Buffer)) -> w::BindGroupEntry<'a> {
    w::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Binds the first `size` bytes of a buffer, for use with a dynamic offset.
pub(super) fn range(buffer: &w::Buffer, size: u64) -> w::BindingResource<'_> {
    w::BindingResource::Buffer(w::BufferBinding {
        buffer,
        offset: 0,
        size: NonZeroU64::new(size),
    })
}

/// Maximum bytes a shader can read through one storage buffer binding.
pub(super) fn binding_limit(device: &w::Device) -> u64 {
    let limits = device.limits();
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
}

/// Returns the largest buffer that a shader can use, or an error if `bytes` is more.
pub(super) fn check(device: &w::Device, bytes: u64) -> Result<u64> {
    let most = binding_limit(device);
    ensure!(
        bytes <= most,
        "a list of what to draw needs {bytes} bytes, but this device allows {most}"
    );
    Ok(most)
}

/// A buffer that is replaced by a larger one when it's too small.
#[derive(Default)]
pub(super) struct Growing(Option<w::Buffer>);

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
            label: Some("Voxlets meshlet lists"),
            size: if size > most { bytes } else { size },
            usage: usage | U::STORAGE,
            mapped_at_creation: false,
        });
        Ok(self.0.insert(buffer).clone())
    }
}

/// Return validation, memory and internal GPU errors through `Result`.
pub(super) fn guarded<T>(device: &w::Device, run: impl FnOnce() -> Result<T>) -> Result<T> {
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
pub(super) struct GpuError(pub String);

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GpuError {}
