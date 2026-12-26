//! Stores baked voxels on the GPU and copies them to and from the CPU.
use super::*;
use crate::voxels::encoding::{Encoding, Plan, Profile};

/// Number of 32-bit words per level. Must match the report layout in `field.wesl`.
pub(super) const REPORT: usize = 10;
const INVALID: u32 = 1;
const NOT_HALF: u32 = 2;
const NOT_BYTES: u32 = 4;
const UNTRACED: u32 = 8;

/// Matches `Params` in `field.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Params {
    pub blocks: glam::UVec3,
    pub stride: u32,
    pub start: u32,
    pub slot: u32,
    pub edge: f32,
    pub seed: u32,
    pub solid: u32,
    pub pad: [u32; 3],
}

/// Shaders that turn baked cells into finished levels.
pub(super) struct Pipelines {
    pub rank: w::ComputePipeline,
    pub list: w::ComputePipeline,
    pub keep: w::ComputePipeline,
    pub pack: w::ComputePipeline,
    /// Along X, then Y, then Z.
    pub jumps: [w::ComputePipeline; 3],
}

impl Pipelines {
    pub fn new(device: &w::Device) -> Self {
        let compile = compile(device, "Voxlets packing", crate::voxels::FIELD);
        let pipeline = |entry| compile(entry, &[]);
        Self {
            rank: pipeline("rank"),
            list: pipeline("list"),
            keep: pipeline("keep"),
            pack: pipeline("pack"),
            jumps: ["jump_x", "jump_y", "jump_z"].map(pipeline),
        }
    }
}

/// Returns the starting report for one level.
pub(super) fn blank_report() -> [u32; REPORT] {
    let mut words = [0; REPORT];
    // Start each minimum above every value the shader might find.
    words[2] = u32::MAX;
    words[4..7].fill(u32::MAX);
    words
}

/// Returns true if the report shows no missed cells at this level.
/// The GPU can stop tracing early without reporting an error.
pub(super) fn is_traced(report: &[u32; REPORT]) -> bool {
    report[1] & UNTRACED == 0
}

/// Pair each report with its grid in level order to find bounds and usable storage formats.
/// Returns an error if a voxel holds a value that can't be stored.
pub(super) fn profile(
    reports: &[[u32; REPORT]],
    grids: impl Iterator<Item = Grid>,
) -> Result<Profile> {
    let filled = || reports.iter().filter(|r| r[0] > 0);
    let problems = reports.iter().fold(0, |all, r| all | r[1]);
    ensure!(
        problems & INVALID == 0,
        "the GPU produced voxels that can't be stored"
    );
    let lowest = filled().map(|r| r[2]).min();
    let highest = filled().map(|r| r[3]).max();
    let levels = reports.iter().zip(grids).map(|(r, grid)| {
        let corner = |at: usize, step: u32| {
            let cell = glam::UVec3::from_slice(&r[at..at + 3]) + step;
            grid.lower + cell.as_vec3() * grid.edge
        };
        (r[0] > 0).then(|| (corner(4, 0), corner(7, 1)))
    });
    Ok(Profile::from_parts(
        lowest.filter(|_| lowest == highest),
        problems & NOT_HALF == 0,
        problems & NOT_BYTES == 0,
        levels,
    ))
}

/// All voxels of one size in a GPU buffer.
#[derive(Clone, Debug)]
pub struct GpuLevel {
    pub grid: Grid,
    /// The voxels in the format of [`Level::words`].
    pub buffer: w::Buffer,
    /// Number of 32-bit words in the buffer.
    pub words: u32,
    /// Number of occupied cells.
    pub cells: u32,
}

/// Finished voxels in GPU buffers, finest first.
#[derive(Clone, Debug)]
pub struct GpuVoxels {
    pub fit: Fit,
    pub levels: Vec<GpuLevel>,
    /// Bounds of the occupied cells at each size and the compact formats the voxels support.
    pub profile: Profile,
}

/// Matches `Params` in `encode.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct EncodeParams {
    blocks: glam::UVec3,
    stride: u32,
    output_stride: u32,
    flags: u32,
    payload: u32,
    end: u32,
    cells: u32,
    start: u32,
    pad: [u32; 2],
}

/// Shaders that store finished levels in the compact format.
pub(super) struct Encoder {
    copy_blocks: w::ComputePipeline,
    records: w::ComputePipeline,
}

impl Encoder {
    fn new(device: &w::Device) -> Self {
        let compile = compile(device, "Voxlets encoding", crate::voxels::ENCODE);
        let pipeline = |entry| compile(entry, &[]);
        Self {
            copy_blocks: pipeline("copy_blocks"),
            records: pipeline("records"),
        }
    }
}

impl GpuVoxels {
    /// Returns a GPU buffer and its layout for each level, finest first. Use [`Plan::byte_len`]
    /// for the size of the drawing data. [`Encoding::Original`] returns the existing buffers.
    ///
    /// The first conversion with a baker compiles shaders. Returns an error if an output
    /// buffer exceeds the device limit or the GPU rejects the submission.
    pub fn encode(&self, baker: &GpuBaker, encoding: Encoding) -> Result<Vec<(w::Buffer, Plan)>> {
        let shared = &baker.0;
        let mut encoder = shared.device.create_command_encoder(&Default::default());
        let levels = self.levels.iter();
        let results = levels
            .map(|level| self.encode_level(shared, &mut encoder, level, encoding))
            .collect::<Result<_>>()?;
        shared.submit(encoder)?;
        Ok(results)
    }

    fn encode_level(
        &self,
        shared: &Shared,
        encoder: &mut w::CommandEncoder,
        level: &GpuLevel,
        encoding: Encoding,
    ) -> Result<(w::Buffer, Plan)> {
        let cells = level.cells as usize;
        let plan = self
            .profile
            .plan_size(level.grid, self.fit, cells, encoding);
        let Some(prefix) = plan.prefix() else {
            return Ok((level.buffer.clone(), plan));
        };
        let shaders = shared.encoder.get_or_init(|| Encoder::new(&shared.device));
        let usage = U::STORAGE | U::COPY_SRC | U::COPY_DST;
        let output = shared.empty("voxels", plan.byte_len() as u64, usage)?;
        shared
            .queue
            .write_buffer(&output, 0, bytemuck::cast_slice(&prefix));

        let [flags, _, payload, end] = prefix;
        let blocks = level.grid.dims / 4;
        let params = EncodeParams {
            blocks,
            stride: self.fit.stride() as u32,
            output_stride: flags >> 8,
            flags: flags & 0xff,
            payload,
            end,
            cells: level.cells,
            start: 0,
            pad: [0; 2],
        };
        let entries = [
            (1, level.buffer.as_entire_binding()),
            (2, output.as_entire_binding()),
        ];
        // Split large levels into batches that fit the workgroup limit.
        let mut run = |pipeline, items: u32| {
            for range in ranges(items.div_ceil(64), MOST_GROUPS) {
                let params = EncodeParams {
                    start: range.start * 64,
                    ..params
                };
                shared.run(encoder, pipeline, &params, &entries, range.len() as u32);
            }
        };
        run(&shaders.copy_blocks, blocks.element_product());
        run(&shaders.records, level.cells.div_ceil(2));
        Ok((output, plan))
    }

    /// Uploads baked voxels of every size. Returns an error if a buffer would be larger than
    /// the device allows.
    ///
    /// To load voxels only when they are needed, use a
    /// [`Loader`](crate::draw::Loader) instead.
    pub fn upload(baker: &GpuBaker, voxels: &Voxels) -> Result<Self> {
        let shared = &baker.0;
        let usage = U::STORAGE | U::COPY_SRC | U::COPY_DST;
        let levels = voxels.levels().iter().map(|level| {
            let words = level.words();
            let buffer = shared.empty("voxels", level.byte_len() as u64, usage)?;
            shared
                .queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(words));
            Ok(GpuLevel {
                grid: level.grid(),
                buffer,
                words: words.len() as u32,
                cells: level.occupied() as u32,
            })
        });
        Ok(Self {
            fit: voxels.levels()[0].fit(),
            levels: levels.collect::<Result<_>>()?,
            profile: Profile::new(voxels),
        })
    }

    /// Copies the voxels to the CPU with the model and settings fingerprint in `source`.
    /// Returns an error if the GPU copy fails or the voxel data is invalid.
    ///
    /// This waits for the GPU. Call it on a background thread if an app is drawing.
    pub fn read(&self, baker: &GpuBaker, source: [u8; 16]) -> Result<Voxels> {
        let shared = &baker.0;
        let mut encoder = shared.device.create_command_encoder(&Default::default());
        let copy = self.record_copy(&shared.device, &mut encoder);
        wait_for(&shared.device, &shared.submit(encoder)?)?;
        copy.wait(source)
    }

    /// Records a copy to the CPU. You can record several copies on the same encoder.
    /// Submit it, call [`wait_for`] on the submission, then call [`VoxelCopy::wait`] for each copy.
    pub fn record_copy(&self, device: &w::Device, encoder: &mut w::CommandEncoder) -> VoxelCopy {
        let copy = |level: &GpuLevel| {
            let read = Readback::record(device, encoder, &level.buffer);
            (level.grid, read)
        };
        VoxelCopy {
            fit: self.fit,
            levels: self.levels.iter().map(copy).collect(),
        }
    }
}

/// A pending copy to the CPU recorded by [`GpuVoxels::record_copy`].
pub struct VoxelCopy {
    fit: Fit,
    levels: Vec<(Grid, Readback)>,
}

impl VoxelCopy {
    /// Stores the model and settings fingerprint `source` with the returned voxels.
    /// Submit the copy first. Unless it has finished, another thread must poll the device
    /// or this call can block indefinitely. Returns an error for lost or invalid data.
    pub fn wait(self, source: [u8; 16]) -> Result<Voxels> {
        let levels = self.levels.into_iter().map(|(grid, read)| {
            let words = read.wait()?;
            Ok(Level::from_words(grid, self.fit, words)?)
        });
        Ok(Voxels::new(source, levels.collect::<Result<_>>()?)?)
    }
}
