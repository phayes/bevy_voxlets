//! Packs baked cells, and holds the finished voxels.
use super::*;
use voxlets_core::encoding::{Encoding, Plan, Profile};

/// Words in each level's part of the report. `field.wesl` describes them.
pub(super) const REPORT: usize = 11;
const INVALID: u32 = 1;
const NOT_HALF: u32 = 2;
const NOT_BYTES: u32 = 4;

/// Matches `Params` in `field.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Params {
    pub blocks: glam::UVec3,
    pub stride: u32,
    pub start: u32,
    pub slot: u32,
    pub pad: [u32; 2],
}

/// Shaders that turn baked cells into finished levels.
pub(super) struct Pipelines {
    pub rank: w::ComputePipeline,
    pub list: w::ComputePipeline,
    pub keep: w::ComputePipeline,
    pub pack: w::ComputePipeline,
}

impl Pipelines {
    pub fn new(device: &w::Device) -> Self {
        let compile = compile(device, "Voxlets packing", voxlets_shaders::FIELD);
        let pipeline = |entry| compile(entry, &[]);
        Self {
            rank: pipeline("rank"),
            list: pipeline("list"),
            keep: pipeline("keep"),
            pack: pipeline("pack"),
        }
    }
}

/// Returns the starting report for one level.
pub(super) fn blank_report() -> [u32; REPORT] {
    let mut words = [0; REPORT];
    // These hold minimums.
    words[3] = u32::MAX;
    words[5..8].fill(u32::MAX);
    words
}

/// Describes a whole field from the shaders' report on each level and that level's grid.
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
    let lowest = filled().map(|r| r[3]).min();
    let highest = filled().map(|r| r[4]).max();
    let levels = reports.iter().zip(grids).map(|(r, grid)| {
        let corner = |at: usize, step: u32| {
            let cell = glam::UVec3::from_slice(&r[at..at + 3]) + step;
            grid.lower + cell.as_vec3() * grid.edge
        };
        let occupied = (r[0] > 0).then(|| (corner(5, 0), corner(8, 1)));
        (r[2] as usize, occupied)
    });
    Ok(Profile::from_parts(
        lowest.filter(|_| lowest == highest),
        problems & NOT_HALF == 0,
        problems & NOT_BYTES == 0,
        levels,
    ))
}

/// One size of voxels in a GPU buffer.
#[derive(Clone, Debug)]
pub struct GpuLevel {
    pub grid: Grid,
    /// The same words as [`Level::words`]. On every level but the finest, they are
    /// followed by one `f32` for each block of 4×4×4 cells: the error from drawing that
    /// block in place of the finer cells it covers.
    pub buffer: w::Buffer,
    /// Words before the errors.
    pub words: u32,
    /// Cells that hold something.
    pub cells: u32,
}

/// Finished voxels in GPU buffers, finest first.
#[derive(Clone, Debug)]
pub struct GpuVoxels {
    pub fit: Fit,
    pub levels: Vec<GpuLevel>,
    /// The box around the voxels on each level, and which compact formats suit them.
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

/// Shaders that store finished levels in the smaller formats.
pub(super) struct Encoder {
    copy_blocks: w::ComputePipeline,
    group_blocks: w::ComputePipeline,
    rank: w::ComputePipeline,
    fill_groups: w::ComputePipeline,
    records: w::ComputePipeline,
}

impl Encoder {
    fn new(device: &w::Device) -> Self {
        let compile = compile(device, "Voxlets encoding", voxlets_shaders::ENCODE);
        let pipeline = |entry| compile(entry, &[]);
        Self {
            copy_blocks: pipeline("copy_blocks"),
            group_blocks: pipeline("group_blocks"),
            rank: pipeline("rank"),
            fill_groups: pipeline("fill_groups"),
            records: pipeline("records"),
        }
    }
}

impl GpuVoxels {
    /// Stores every level in a format for drawing. Returns the buffers, with a description
    /// of each. A level that the format leaves unchanged shares its buffer with this field,
    /// so it may be followed by errors that [`Plan::byte_len`] doesn't count.
    ///
    /// `sparse` leaves empty blocks out of the block directory where that saves space.
    ///
    /// The first call for a baker takes longer, because it compiles shaders.
    pub fn encode(
        &self,
        baker: &GpuBaker,
        encoding: Encoding,
        sparse: bool,
    ) -> Result<Vec<(w::Buffer, Plan)>> {
        let shared = &baker.0;
        let mut encoder = shared.device.create_command_encoder(&Default::default());
        let results = (0..self.levels.len())
            .map(|k| self.encode_level(shared, &mut encoder, k, encoding, sparse))
            .collect::<Result<_>>()?;
        shared.submit(encoder)?;
        Ok(results)
    }

    fn encode_level(
        &self,
        shared: &Shared,
        encoder: &mut w::CommandEncoder,
        k: usize,
        encoding: Encoding,
        sparse: bool,
    ) -> Result<(w::Buffer, Plan)> {
        let level = &self.levels[k];
        let cells = level.cells as usize;
        let plan = self
            .profile
            .plan_size(level.grid, self.fit, cells, k, encoding, sparse);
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
        // Runs a shader for every item, with a number of items in each workgroup.
        let mut run = |pipeline, entries: &[Entry], items: u32, per_group: u32| {
            for range in ranges(items.div_ceil(per_group), MOST_GROUPS) {
                let params = EncodeParams {
                    start: range.start * per_group,
                    ..params
                };
                shared.run(encoder, pipeline, &params, entries, range.len() as u32);
            }
        };
        if plan.grouped() {
            let groups = blocks.map(|n| n.div_ceil(4)).element_product();
            run(&shaders.group_blocks, &entries, groups, 1);
            run(&shaders.rank, &entries[1..], 1, 1);
            run(&shaders.fill_groups, &entries, groups, 1);
        } else {
            run(&shaders.copy_blocks, &entries, blocks.element_product(), 64);
        }
        run(&shaders.records, &entries, level.cells.div_ceil(2), 64);
        Ok((output, plan))
    }

    /// Uploads voxels that were baked earlier, such as from a file. `skip` is how many of
    /// the finest levels to leave out to save memory.
    ///
    /// Returns an error if that leaves nothing, or if a buffer would be larger than the
    /// device allows.
    pub fn upload(baker: &GpuBaker, voxels: &Voxels, skip: usize) -> Result<Self> {
        let count = voxels.levels().len();
        ensure!(skip < count, "can't leave out {skip} of {count} levels");
        let shared = &baker.0;
        let usage = U::STORAGE | U::COPY_SRC | U::COPY_DST;
        let levels = voxels.levels().iter().enumerate().skip(skip);
        let levels = levels.map(|(k, level)| {
            // Each level but the finest is followed by the errors of drawing it early.
            let finer = (k > skip).then(|| k - 1);
            let errors = finer.and_then(|finer| voxels.cluster(finer));
            let errors: &[u32] = errors.map_or(&[], |(_, e)| bytemuck::cast_slice(e));
            let words = level.words();
            let buffer = shared.empty("voxels", (words.len() + errors.len()) as u64 * 4, usage)?;
            let end = words.len() as u64 * 4;
            shared
                .queue
                .write_buffer(&buffer, 0, bytemuck::cast_slice(words));
            shared
                .queue
                .write_buffer(&buffer, end, bytemuck::cast_slice(errors));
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
            profile: Profile::new(voxels).without_finest(skip),
        })
    }

    /// Copies the voxels back to the CPU to save them, and waits for the copy. `source`
    /// identifies the model and settings, and is stored with the voxels.
    pub fn read(&self, baker: &GpuBaker, source: [u8; 16]) -> Result<Voxels> {
        let shared = &baker.0;
        let mut encoder = shared.device.create_command_encoder(&Default::default());
        let copy = self.record_copy(&shared.device, &mut encoder);
        let submission = shared.submit(encoder)?;
        shared.device.poll(w::PollType::Wait {
            submission_index: Some(submission),
            timeout: None,
        })?;
        copy.wait(source)
    }

    /// Records copying the voxels back to the CPU. Use this to copy several sets of voxels
    /// in one submission. Submit the encoder and wait for it with
    /// [`Device::poll`](w::Device::poll), then call [`VoxelCopy::wait`].
    pub fn record_copy(&self, device: &w::Device, encoder: &mut w::CommandEncoder) -> VoxelCopy {
        let copy = |level: &GpuLevel| VoxelLevelCopy {
            grid: level.grid,
            words: level.words as usize,
            read: Readback::record(device, encoder, &level.buffer),
        };
        VoxelCopy {
            fit: self.fit,
            levels: self.levels.iter().map(copy).collect(),
        }
    }
}

/// Voxels on their way back to the CPU, from [`GpuVoxels::record_copy`].
pub struct VoxelCopy {
    fit: Fit,
    levels: Vec<VoxelLevelCopy>,
}

struct VoxelLevelCopy {
    grid: Grid,
    /// Words that describe voxels. The errors of drawing the level early come after them.
    words: usize,
    read: Readback,
}

impl VoxelCopy {
    /// Waits for the voxels. The copy must have been submitted and finished, or another
    /// thread must be polling the device. `source` identifies the model and settings, and
    /// is stored with the voxels.
    pub fn wait(self, source: [u8; 16]) -> Result<Voxels> {
        let mut levels = vec![];
        let mut errors = vec![];
        for level in self.levels {
            let mut words: Vec<u32> = level.read.wait()?;
            let tail = words.split_off(level.words);
            if !levels.is_empty() {
                errors.push(tail.into_iter().map(f32::from_bits).collect());
            }
            levels.push(Level::from_words(level.grid, self.fit, words)?);
        }
        Ok(Voxels::from_calibrated(source, levels, errors)?)
    }
}
