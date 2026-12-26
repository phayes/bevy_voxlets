//! Select and draw meshlets for a camera and its shadow maps, then recheck hidden meshlets.
use crate::buffer::{
    Bindings, Formats, Growing, PREVIOUS, READ, Resources, VIEW, WRITE, binding_limit,
    buffer_entry, check, range, whole,
};
use crate::meshlets::{
    MARK, PICK, SPREAD, hidden,
    meshes::{Batch, MATERIAL, Meshes, NEW_DEPTH, PAINTED, SKIP_HIDDEN, TWO_SIDED, UNINDEXED},
    plan::{CHUNK, Item, Lengths, Pair, Plan},
};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use glam::UVec4;
use std::{
    borrow::Cow,
    ops::Range,
    sync::{Arc, OnceLock},
};
use wgpu::{self as w, BufferUsages as U};

/// Bytes per batch in `counts`.
const COUNTS: u64 = 48;
/// Bytes per batch in `calls`, which starts with the indexed draw.
const CALLS: u64 = 64;
/// Byte offset within a row of `calls` for drawing without the index buffer.
const PLAIN: u64 = 32;
/// Bytes per run in `steps`. Each dispatch occupies `STEP` bytes.
const STEPS: u64 = 64;
const STEP: u64 = 16;
/// Most workgroups in one row of a dispatch. Must match `pick.wesl`.
const ROW: u32 = 32768;
/// Bytes per entry for visible placements, groups and meshlets, in that order. The list of
/// meshlets has room for each of them twice, because the index buffer can leave some out.
pub const ENTRIES: Lengths = [400, 8, 16];
/// Bytes per meshlet that may be hidden.
const HIDDEN: u64 = 8;
/// Bytes per triangle in the index buffer.
const TRIANGLE: u64 = 12;
/// Smallest and largest index buffer. Meshlets that don't fit are drawn without it, which takes
/// longer.
const INDEX_BYTES: [u64; 2] = [4 << 20, 128 << 20];

/// Mesh properties that select a drawing pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kind {
    holes: bool,
    two_sided: bool,
    /// Whether placements can fade out or give up pixels to something else.
    fades: bool,
}

impl Kind {
    /// One-sided triangles that need a test for every pixel.
    pub const TESTED: Self = Self {
        holes: true,
        two_sided: false,
        fades: true,
    };

    /// Set `holes` for a surface with an alpha cutoff.
    pub fn new(holes: bool, two_sided: bool, fades: bool) -> Self {
        Self {
            holes,
            two_sided,
            fades,
        }
    }

    /// Every kind there is, for [`Pipelines::warm`].
    pub fn all() -> [Self; 8] {
        [0, 1, 2, 3, 4, 5, 6, 7].map(|k| Self::new(k & 1 != 0, k & 2 != 0, k & 4 != 0))
    }

    pub fn fades(&self) -> bool {
        self.fades
    }
}

/// A shader of your own that draws meshlets, and the names of its entry points.
///
/// Write it in WESL with the functions in `lodlets::draw::meshlets`, and compile it to WGSL with
/// `lodlets_wesl::shader_packages`. Every pixel shader in the camera passes and
/// [`Self::shadow`] that tests its pixels must call `given_away` or `casts_no_shadow`. A shader
/// that never calls them can only draw objects that don't fade. For others, creating the
/// pipeline fails with a validation error.
#[derive(Clone)]
pub struct Program {
    /// WGSL source.
    pub source: Cow<'static, str>,
    /// Vertex shader, then the pixel shaders for solid triangles and for those that need a
    /// test for every pixel.
    pub vertex: &'static str,
    pub solid: &'static str,
    pub tested: &'static str,
    /// `None` if nothing drawn with this casts shadows.
    pub shadow: Option<ShadowProgram>,
    /// Test every pixel, even in objects that aren't fading.
    pub always_fades: bool,
    /// Textures, buffers and samplers of your own, if the shader needs any.
    pub resources: Option<Resources>,
}

/// Entry points for shadow maps.
#[derive(Clone, Copy)]
pub struct ShadowProgram {
    pub vertex: &'static str,
    /// Pixel shader for triangles that need a test for every pixel. Solid ones have none.
    pub holes: &'static str,
    /// Vertex and pixel shaders for devices that would otherwise cut off casters in front of
    /// the near plane.
    pub clamped_vertex: &'static str,
    pub clamped_depth: &'static str,
}

/// A compiled [`Program`]. Use it with only one [`Pipelines`].
pub struct Shader {
    module: w::ShaderModule,
    program: Program,
    /// Camera and shadow pipelines, indexed by two-sided, holes and fades bits.
    made: [[OnceLock<w::RenderPipeline>; 8]; 2],
}

impl Shader {
    pub fn new(device: &w::Device, program: Program) -> Self {
        Self {
            module: device.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("LODlets meshlets"),
                source: w::ShaderSource::Wgsl(program.source.clone()),
            }),
            program,
            made: Default::default(),
        }
    }

    /// Whether anything drawn with this casts shadows.
    pub fn casts_shadows(&self) -> bool {
        self.program.shadow.is_some()
    }
}

/// One stage of choosing meshlets.
pub struct Stage {
    pipeline: w::ComputePipeline,
    frame: w::BindGroupLayout,
    pub(crate) mesh: w::BindGroupLayout,
}

/// Selection variant for applications supplying material pipelines. The kernel
/// adds one storage output at group 0 binding 13, indexed by placement. The vertex
/// shader reads those rows from group 2 binding 0. Stride is in bytes.
#[derive(Clone, Copy)]
pub struct PlacementTable {
    pub selection: &'static str,
    pub stride: u32,
}

pub struct Pipelines {
    placement_stride: Option<u32>,
    pub formats: Formats,
    /// Marks a new mesh's meshlets that can't be drawn with an index buffer.
    pub(crate) mark: w::ComputePipeline,
    /// Test placements, groups and meshlets in order. The fourth stage rechecks hidden meshlets.
    /// The last one writes the index buffer, after the third stage and after the fourth.
    pub(crate) pick: [Stage; 5],
    /// Set the sizes of the next step after each of the first three stages, then those of the
    /// fourth stage and of the draws after it.
    plan: [Stage; 5],
    /// Write the pairs and the items of crowds.
    spread: [w::ComputePipeline; 2],
    spreads: w::BindGroupLayout,
    /// Draws meshes that have no material.
    pub matte: Arc<Shader>,
    frame: w::BindGroupLayout,
    pub(crate) mesh: w::BindGroupLayout,
    views: w::BindGroupLayout,
    /// Bind groups 1 and 2 of a [`PipelineMaterial`], and their entries. Their vertex shader
    /// reads seven storage buffers, and some devices allow only eight.
    pub(crate) shape: w::BindGroupLayout,
    pub(crate) table: w::BindGroupLayout,
    pub shape_entries: [w::BindGroupLayoutEntry; 4],
    pub table_entries: [w::BindGroupLayoutEntry; 4],
    /// Whether the device can draw shadow casters beyond the near plane without clipping.
    pub unclipped: bool,
    /// Placeholder for missing colour or normal maps.
    pub(crate) blank: w::TextureView,
    pub(crate) hidden: hidden::Pipelines,
}

impl Pipelines {
    /// `matte` draws meshes that have no material.
    pub(crate) fn new(
        device: &w::Device,
        formats: Formats,
        matte: Program,
        placements: Option<PlacementTable>,
    ) -> Self {
        let layout = |entries: &[w::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some("LODlets meshlets"),
                entries,
            })
        };

        // Bind only the buffers each stage uses to stay within device limits.
        let pick = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("LODlets meshlets"),
            source: w::ShaderSource::Wgsl(placements.map_or(PICK, |p| p.selection).into()),
        });
        const COMPUTE: w::ShaderStages = w::ShaderStages::COMPUTE;
        let stage = |entry, frame: &[(u32, w::BufferBindingType)], pyramid, mesh: &[u32]| {
            let uniform = w::BufferBindingType::Uniform;
            let batch = buffer_entry(0, COMPUTE, uniform, Some(size_of::<Batch>() as u64));
            let frame = frame
                .iter()
                .filter(|&&(k, _)| k != 13 || placements.is_some())
                .map(|&(k, ty)| buffer_entry(k, COMPUTE, ty, None));
            let mut frame: Vec<_> = std::iter::once(batch).chain(frame).collect();
            if pyramid {
                frame.push(w::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: COMPUTE,
                    ty: w::BindingType::Texture {
                        sample_type: hidden::SAMPLES,
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                });
            }
            let frame = layout(&frame);
            let mesh = mesh.iter().map(|&k| buffer_entry(k, COMPUTE, READ, None));
            let mesh = layout(&mesh.collect::<Vec<_>>());
            let together = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(&frame), Some(&mesh)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&together),
                module: &pick,
                entry_point: Some(entry),
                compilation_options: pecania::geometry_pipeline_options(&[]),
                cache: None,
            });
            Stage {
                pipeline,
                frame,
                mesh,
            }
        };
        let stages = [
            stage(
                "places",
                &[
                    (1, WRITE),
                    (2, WRITE),
                    (5, READ),
                    (7, READ),
                    (8, READ),
                    (9, READ),
                    (13, WRITE),
                ],
                false,
                &[2],
            ),
            stage(
                "groups_in_view",
                &[(1, WRITE), (2, WRITE), (3, WRITE), (5, READ), (12, WRITE)],
                false,
                &[3, 4],
            ),
            stage(
                "meshlets_in_view",
                &[(1, WRITE), (2, WRITE), (3, WRITE), (4, WRITE), (10, WRITE)],
                true,
                &[3, 5, 6],
            ),
            stage(
                "hidden_in_view",
                &[(1, WRITE), (2, WRITE), (4, WRITE), (10, WRITE)],
                true,
                &[5, 6],
            ),
            stage(
                "write_indices",
                &[
                    (1, WRITE),
                    (2, WRITE),
                    (4, WRITE),
                    (12, WRITE),
                    (15, WRITE),
                    (16, WRITE),
                ],
                false,
                &[5, 7],
            ),
        ];

        // These share a bind group, so list the buffers of all of them.
        let buffers = [
            (1, WRITE),
            (5, READ),
            (6, WRITE),
            (12, WRITE),
            (14, READ),
            (15, WRITE),
            (17, WRITE),
        ];
        let plan = [
            "plan_groups",
            "plan_meshlets",
            "plan_draws",
            "plan_hidden",
            "plan_late",
        ];
        let plan = plan.map(|entry| stage(entry, &buffers, false, &[]));

        let spreads = [READ, READ, READ, READ, READ, WRITE, WRITE];
        let spreads = (0..).zip(spreads);
        let spreads = spreads.map(|(k, ty)| buffer_entry(k, COMPUTE, ty, None));
        let spreads = layout(&spreads.collect::<Vec<_>>());
        let spread = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("LODlets crowds"),
            source: w::ShaderSource::Wgsl(SPREAD.into()),
        });
        let together = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("LODlets crowds"),
            bind_group_layouts: &[Some(&spreads)],
            immediate_size: 0,
        });
        let spread = ["pairs_of", "items_of"].map(|entry| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&together),
                module: &spread,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });

        let mark = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("LODlets mark meshlets"),
            source: w::ShaderSource::Wgsl(MARK.into()),
        });
        let mark = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("LODlets mark meshlets"),
            layout: None,
            module: &mark,
            entry_point: Some("mark_flat"),
            compilation_options: Default::default(),
            cache: None,
        });

        let vertex = |k| buffer_entry(k, w::ShaderStages::VERTEX, READ, None);
        let texture = |binding| w::BindGroupLayoutEntry {
            binding,
            visibility: w::ShaderStages::FRAGMENT,
            ty: w::BindingType::Texture {
                sample_type: w::TextureSampleType::Float { filterable: true },
                view_dimension: w::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler = w::BindGroupLayoutEntry {
            binding: 7,
            visibility: w::ShaderStages::FRAGMENT,
            ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
            count: None,
        };
        let uniform = |k, size| {
            let both = w::ShaderStages::VERTEX_FRAGMENT;
            buffer_entry(k, both, w::BufferBindingType::Uniform, Some(size))
        };
        let blank = device.create_texture(&w::TextureDescriptor {
            label: Some("LODlets meshlets"),
            size: w::Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba8Unorm,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shape_entries = [1, 2, 3, 4].map(vertex);
        let table_entries = [
            buffer_entry(0, w::ShaderStages::VERTEX_FRAGMENT, READ, None),
            uniform(1, size_of::<Batch>() as u64),
            vertex(2),
            vertex(3),
        ];
        Self {
            placement_stride: placements.map(|p| p.stride),
            formats,
            mark,
            pick: stages,
            plan,
            spread,
            spreads,
            matte: Shader::new(device, matte).into(),
            frame: layout(&[
                uniform(0, size_of::<Batch>() as u64),
                vertex(1),
                vertex(2),
                vertex(3),
            ]),
            mesh: layout(&[
                vertex(0),
                vertex(1),
                vertex(2),
                vertex(3),
                vertex(4),
                texture(5),
                texture(6),
                sampler,
            ]),
            shape: layout(&shape_entries),
            shape_entries,
            table: layout(&table_entries),
            table_entries,
            views: layout(&[uniform(0, VIEW), uniform(1, PREVIOUS)]),
            unclipped: device.features().contains(w::Features::DEPTH_CLIP_CONTROL),
            blank: blank.create_view(&Default::default()),
            hidden: hidden::Pipelines::new(device),
        }
    }

    /// Compiles a shader's pipelines for the camera and for shadow maps before the first draw
    /// of this kind. Otherwise that draw waits for them.
    pub fn warm(&self, device: &w::Device, shader: &Shader, kind: Kind) {
        self.draw(device, shader, false, kind);
        if shader.casts_shadows() {
            self.draw(device, shader, true, kind);
        }
    }

    /// Compiles each pipeline on first use. Panics if `shadow` is true for a shader that casts
    /// no shadows.
    fn draw<'a>(
        &self,
        device: &w::Device,
        shader: &'a Shader,
        shadow: bool,
        kind: Kind,
    ) -> &'a w::RenderPipeline {
        let program = &shader.program;
        let fades = kind.fades || program.always_fades;
        let bits = [kind.two_sided, kind.holes, fades].map(usize::from);
        let slot = bits[0] + 2 * bits[1] + 4 * bits[2];
        shader.made[usize::from(shadow)][slot].get_or_init(|| {
            let views = (!shadow).then_some(&self.views);
            let own = program.resources.as_ref().map(|own| &own.layout);
            let groups = [Some(&self.frame), Some(&self.mesh), views, own];
            let used = groups.iter().rposition(Option::is_some).unwrap_or(0);
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("LODlets meshlets"),
                bind_group_layouts: &groups[..=used],
                immediate_size: 0,
            });
            let targets = self.formats.targets();
            let tested = kind.holes || fades;
            let (vertex, fragment) = if shadow {
                let own = program.shadow.expect("this shader casts no shadows");
                match self.unclipped {
                    true => (own.vertex, tested.then_some(own.holes)),
                    false => (own.clamped_vertex, Some(own.clamped_depth)),
                }
            } else {
                (
                    program.vertex,
                    Some(if tested {
                        program.tested
                    } else {
                        program.solid
                    }),
                )
            };
            // Shaders that never fade don't declare this constant.
            let constants: &[_] = if fades { &[("1", 1.)] } else { &[] };
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("LODlets meshlets"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &shader.module,
                    entry_point: Some(vertex),
                    // Match selection arithmetic so positions agree with visibility tests.
                    compilation_options: pecania::geometry_pipeline_options(&[]),
                    buffers: &[],
                },
                fragment: fragment.map(|entry| w::FragmentState {
                    module: &shader.module,
                    entry_point: Some(entry),
                    compilation_options: w::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    targets: if shadow { &[] } else { &targets },
                }),
                primitive: w::PrimitiveState {
                    cull_mode: (!kind.two_sided).then_some(w::Face::Back),
                    unclipped_depth: shadow && self.unclipped,
                    ..Default::default()
                },
                depth_stencil: Some(w::DepthStencilState {
                    format: self.formats.depth,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

/// The lists that choosing fills. Views and rounds take turns using them.
#[derive(Default)]
pub struct Lists {
    own: [Growing; 3],
    /// Candidates for a second visibility check. Batch offsets match the visible list.
    hidden: Growing,
    /// One row per visible placement, for each [`PipelineMaterial`].
    table: Growing,
    /// The index buffer.
    indices: Growing,
    /// The most triangles that a frame had, among those reported so far.
    triangles: u64,
}

impl Lists {
    /// Makes room for as many triangles as an earlier frame had. Without these reports, large
    /// scenes take longer to draw.
    pub fn learn(&mut self, totals: &Totals) {
        self.triangles = self.triangles.max(totals.triangles);
    }

    /// Total allocated bytes across all lists.
    pub fn bytes(&self) -> u64 {
        let own = self.own.iter().map(Growing::size).sum::<u64>();
        own + self.hidden.size() + self.table.size() + self.indices.size()
    }
}

/// How to draw one mesh in one kind of view.
#[derive(Clone)]
pub struct Pass {
    /// Without and with fading.
    pub pipelines: [w::RenderPipeline; 2],
    /// Whether triangles that face away are drawn too.
    pub two_sided: bool,
}

/// What to draw one mesh with.
pub enum Material {
    /// Your own shader. The mesh decides whether its back faces show and whether it has holes.
    Shader(Arc<Shader>),
    /// Pipelines from somewhere else, such as a game engine's material system.
    Pipelines(PipelineMaterial),
}

/// A material that brings its own pipelines.
///
/// Their vertex shader reads the mesh from bind group 1, and the placements and visible
/// meshlets from group 2. Use [`Pipelines::shape_entries`] and [`Pipelines::table_entries`] for the layouts.
/// Group 0 comes from [`Bindings::materials`].
pub struct PipelineMaterial {
    /// A number for the shaders, such as the material's place in its bind group.
    pub slot: u32,
    /// Flags for the shaders, copied to each of the mesh's rows in the table of placements.
    pub mesh_flags: u32,
    /// Bind group 3.
    pub group: w::BindGroup,
    pub camera: Pass,
    /// `None` if the material casts no shadows.
    pub shadow: Option<Pass>,
}

impl PipelineMaterial {
    fn pass(&self, view: usize) -> Option<&Pass> {
        match view {
            0 => Some(&self.camera),
            _ => self.shadow.as_ref(),
        }
    }
}

/// Bindings that change with the view.
#[derive(Clone, Copy)]
pub struct Views<'a> {
    /// From [`bind_views`].
    pub own: &'a w::BindGroup,
    pub bindings: Bindings<'a>,
}

/// One camera's buffers, kept from frame to frame.
#[derive(Default)]
pub struct Uploads {
    batches: Growing,
    runs: Growing,
    pairs: Growing,
    items: Growing,
    /// Jobs for the pairs and items of crowds, and the views that these need.
    jobs: [Growing; 3],
    counts: Growing,
    calls: Growing,
    steps: Growing,
    starts: Growing,
    asked: Growing,
    pub last: hidden::Last,
}

/// One batch of a mesh for one view.
struct Draw {
    model: Arc<Meshes>,
    mesh: usize,
    view: usize,
    fades: bool,
    moves: bool,
    shading: Shading,
}

/// Neighbouring batches whose meshes share their tables. They are selected together. Matches
/// `Run` in `drawing.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Run {
    row: u32,
    first_item: u32,
    items: u32,
    first_batch: u32,
    batches: u32,
    first_found: u32,
    most_found: u32,
    first_hidden: u32,
    most_hidden: u32,
    round: u32,
    most_triangles: u32,
    /// Threads per item in `places`. Round the largest placement count in the run up to a power of
    /// two, at most [`CHUNK`].
    lanes: u32,
    /// Fills the space between two dynamic offsets.
    pad: [u32; 52],
}
const _: () = assert!(size_of::<Run>() == size_of::<Batch>());

/// The rows of one entry of [`Plan::rounds`].
struct Round {
    batches: Range<usize>,
    runs: Range<usize>,
}

/// Splits each round into runs. Shadow maps and the camera never share one. Pass the number of
/// triangles that fit in the index buffer.
fn split(plan: &Plan, models: &[Arc<Meshes>], most_triangles: u32) -> (Vec<Run>, Vec<Round>) {
    let mut runs = vec![];
    let tables = |b: &crate::meshlets::plan::Batch| {
        (b.view == 0, b.model, models[b.model].list[b.mesh].tables)
    };
    let rounds = plan.rounds.iter().zip(0..).map(|(round, number)| {
        let first_run = runs.len();
        let mut start = round.start;
        // Items that shaders write are apart from the others.
        let follows = |a: &crate::meshlets::plan::Batch, b: &crate::meshlets::plan::Batch| {
            a.items.end == b.items.start
        };
        let together = |a: &_, b: &_| tables(a) == tables(b) && follows(a, b);
        for own in plan.batches[round.clone()].chunk_by(together) {
            // The items and list entries of neighbouring batches follow each other.
            let (first, last) = (&own[0], &own[own.len() - 1]);
            let most = |k: usize| (last.first[k] + last.most[k] - first.first[k]) as u32;
            let most_count = own.iter().map(|batch| batch.most_count).max();
            runs.push(Run {
                row: runs.len() as u32,
                first_item: first.items.start,
                items: last.items.end - first.items.start,
                first_batch: start as u32,
                batches: own.len() as u32,
                first_found: first.first[1] as u32,
                most_found: most(1),
                first_hidden: first.first[2] as u32,
                most_hidden: most(2),
                round: number,
                most_triangles,
                lanes: most_count.unwrap_or(1).next_power_of_two(),
                pad: [0; 52],
            });
            start += own.len();
        }
        Round {
            batches: round.clone(),
            runs: first_run..runs.len(),
        }
    });
    let rounds = rounds.collect();
    (runs, rounds)
}

/// What draws the pixels of a batch.
enum Shading {
    Shader(Arc<Shader>),
    /// The pipeline and bind group 3 of a [`PipelineMaterial`].
    Pipeline(w::RenderPipeline, w::BindGroup),
    /// The material casts no shadows, so there's nothing to draw.
    Nothing,
}

impl Shading {
    /// Pass the shader of the mesh for when there is no material.
    fn new(material: Option<&Material>, own: &Arc<Shader>, view: usize, fades: bool) -> Self {
        let shader = |shader: &Arc<Shader>| match view == 0 || shader.casts_shadows() {
            true => Self::Shader(shader.clone()),
            false => Self::Nothing,
        };
        match material {
            None => shader(own),
            Some(Material::Shader(own)) => shader(own),
            Some(Material::Pipelines(own)) => match own.pass(view) {
                Some(pass) => {
                    let pipeline = &pass.pipelines[usize::from(fades)];
                    Self::Pipeline(pipeline.clone(), own.group.clone())
                }
                None => Self::Nothing,
            },
        }
    }
}

/// Everything to draw for one camera and its shadows.
pub struct Frame {
    draws: Vec<Draw>,
    runs: Vec<Run>,
    rounds: Vec<Round>,
    counts: w::Buffer,
    /// Indirect draw commands. Each round overwrites those of its batches for the second check.
    calls: w::Buffer,
    steps: w::Buffer,
    indices: w::Buffer,
    /// Triangles that each round asked room for in the index buffer.
    asked: w::Buffer,
    /// Frame bindings in the same order as [`Pipelines::pick`].
    pick: [w::BindGroup; 5],
    plan: w::BindGroup,
    /// What writes the pairs and items of crowds, and the number of jobs for each.
    spread: Option<(w::BindGroup, [u32; 2])>,
    bindings: w::BindGroup,
    /// The same for a [`PipelineMaterial`].
    table: Option<w::BindGroup>,
    empty: w::BindGroup,
    /// Whether the camera defers potentially hidden meshlets for a second check.
    skip: bool,
    uploaded: u64,
}

impl Frame {
    /// Uploads a plan. Keep `models` in the order the plan indexes them. `objects` must have a
    /// [`Row`](crate::buffer::Row) at each [`Object::row`](crate::meshlets::plan::Object::row).
    /// `members` is the list that a [`Crowd`](crate::buffer::Crowd) refers to, and can be
    /// `None` if there are none.
    /// Supply the share of pixels that each part gives up in `shares`. The camera adds
    /// `sharpness` to the texture mip level and uses `phase` to vary the sample pattern. Set
    /// `paint` to draw in debug colours.
    ///
    /// `materials` holds one entry per model with a [`Material`] for each of its meshes.
    /// Models with an empty entry use the [`Shader`] of each mesh.
    ///
    /// Returns `None` for an empty plan or an error if its buffers exceed device limits.
    /// A depth pyramid in [`Uploads::last`] enables a second visibility check.
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        (uploads, lists): (&mut Uploads, &mut Lists),
        plan: &Plan,
        (models, materials): (&[Arc<Meshes>], &[Vec<Material>]),
        (objects, members): (&w::Buffer, Option<&w::Buffer>),
        (shares, sharpness, phase, paint): (&w::Buffer, f32, u32, bool),
    ) -> Result<Option<Self>> {
        if plan.batches.is_empty() {
            return Ok(None);
        }
        let skip = uploads.last.pyramid.is_some();
        let paint = if paint { PAINTED } else { 0 };
        let size = size_of::<Batch>() * plan.batches.len();
        check(device, size as u64)?;
        let draws = plan.batches.iter().map(|b| {
            let material = materials[b.model].get(b.mesh);
            let own = &models[b.model].list[b.mesh].shader;
            Draw {
                model: models[b.model].clone(),
                mesh: b.mesh,
                view: b.view,
                fades: b.fades,
                moves: b.moves,
                shading: Shading::new(material, own, b.view, b.fades),
            }
        });
        let draws: Vec<_> = draws.collect();

        let mut rows = Vec::with_capacity(plan.batches.len());
        // After the first camera round, later rounds can use this frame's depth.
        let mut hides = SKIP_HIDDEN;
        for round in &plan.rounds {
            for i in round.clone() {
                let own = &plan.batches[i];
                let [first_placed, _, first_visible] = own.first.map(|n| n as u32);
                // Batches that draw nothing get no room, so the GPU skips their placements.
                let most = match draws[i].shading {
                    Shading::Nothing => [0; 3],
                    _ => own.most,
                };
                let [most_placed, _, most_visible] = most.map(|n| n as u32);
                let batch = models[own.model].list[own.mesh].batch;
                let skip = skip && own.view == 0;
                let view = &plan.views[&(own.view, own.moves)];
                let material = materials[own.model].get(own.mesh);
                let mut flags = batch.flags | if skip { hides } else { 0 } | paint;
                let material = match material {
                    Some(Material::Pipelines(own)) => Some(own),
                    _ => None,
                };
                if let Some(material) = material {
                    // The pipelines decide whether back faces show.
                    let two_sided = material.pass(own.view).is_some_and(|p| p.two_sided);
                    flags = flags & !TWO_SIDED | if two_sided { TWO_SIDED } else { 0 };
                    flags |= MATERIAL;
                }
                rows.push(Batch {
                    flags,
                    material: material.map_or(0, |m| m.slot),
                    mesh_flags: material.map_or(0, |m| m.mesh_flags),
                    first_placed,
                    most_placed,
                    tests: own.tests,
                    first_visible,
                    most_visible,
                    first_left_out: plan.lengths[2] as u32 + first_visible,
                    sharpness,
                    phase,
                    clip_from_view: view.clip_from_view,
                    image: view.image,
                    near: view.near,
                    shadow: view.shadow.into(),
                    ..batch
                });
            }
            if plan.batches[round.clone()].iter().any(|b| b.view == 0) {
                hides |= NEW_DEPTH;
            }
        }
        let count = rows.len() as u64;

        // Make room for a few more triangles than earlier frames had, but not for more than the
        // largest round could draw.
        let triangles = |b: &Batch| match b.flags & UNINDEXED {
            0 => u64::from(b.most_visible) * u64::from(b.corners / 3),
            _ => 0,
        };
        let longest = plan.rounds.iter();
        let longest = longest.map(|round| rows[round.clone()].iter().map(triangles).sum::<u64>());
        let longest = longest.max().unwrap_or(0).max(1);
        let [least, most] = INDEX_BYTES;
        let expected = TRIANGLE * (lists.triangles + lists.triangles / 4);
        let bytes = (TRIANGLE * longest).min(expected.clamp(least, most));
        let bytes = bytes.min(binding_limit(device));
        let indices = lists.indices.fit(device, bytes, U::INDEX)?;
        let most_triangles = (indices.size() / TRIANGLE) as u32;

        let (runs, rounds) = split(plan, models, most_triangles);

        let mut uploaded = 0;
        let mut upload = |buffer: &mut Growing, bytes: &[u8], usage| -> Result<_> {
            uploaded += bytes.len() as u64;
            let buffer = buffer.fit(device, bytes.len() as u64, usage | U::COPY_DST)?;
            queue.write_buffer(&buffer, 0, bytes);
            Ok(buffer)
        };
        let batches = bytemuck::cast_slice(&rows);
        let batches = upload(&mut uploads.batches, batches, U::UNIFORM)?;
        let run_rows = bytemuck::cast_slice(&runs);
        let run_rows = upload(&mut uploads.runs, run_rows, U::UNIFORM)?;
        // Shaders write what belongs to crowds, so only make room for that.
        let size = size_of::<Pair>() as u64 * u64::from(plan.pair_count);
        uploads.pairs.fit(device, size, U::COPY_DST)?;
        let size = size_of::<Item>() as u64 * u64::from(plan.item_count);
        uploads.items.fit(device, size, U::COPY_DST)?;
        let pairs: &[Pair] = &plan.pairs;
        let pairs = upload(&mut uploads.pairs, bytemuck::cast_slice(pairs), U::empty())?;
        let items: &[Item] = &plan.items;
        let items = upload(&mut uploads.items, bytemuck::cast_slice(items), U::empty())?;
        let mut spread = None;
        if !plan.item_jobs.is_empty() {
            let [first, second, third] = &mut uploads.jobs;
            let none = U::empty();
            let pair_jobs = upload(first, bytemuck::cast_slice(&plan.pair_jobs), none)?;
            let item_jobs = upload(second, bytemuck::cast_slice(&plan.item_jobs), none)?;
            let seers = upload(third, bytemuck::cast_slice(&plan.seers), none)?;
            let members = members.expect("crowds need a list of members");
            let buffers = [
                (0, &pair_jobs),
                (1, &item_jobs),
                (2, &seers),
                (3, members),
                (4, objects),
                (5, &pairs),
                (6, &items),
            ];
            let entries: Vec<_> = buffers.iter().map(whole).collect();
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("LODlets crowds"),
                layout: &pipelines.spreads,
                entries: &entries,
            });
            let jobs = [plan.pair_jobs.len(), plan.item_jobs.len()];
            spread = Some((group, jobs.map(|n| n as u32)));
        }
        let usage = U::COPY_DST | U::COPY_SRC;
        let counts = uploads.counts.fit(device, COUNTS * count, usage)?;
        let calls = uploads.calls.fit(device, CALLS * count, U::INDIRECT)?;
        // Each round asks once before and once after the second check.
        let size = 2 * 4 * rounds.len() as u64;
        let asked = uploads.asked.fit(device, size, U::COPY_DST)?;
        let size = STEPS * runs.len() as u64;
        let steps = uploads.steps.fit(device, size, U::INDIRECT)?;
        let starts = uploads.starts.fit(device, 4 * count, U::empty())?;
        let mut list = |k: usize| {
            let bytes = plan.lengths[k].max(1) * ENTRIES[k];
            lists.own[k].fit(device, bytes, U::empty())
        };
        let (placed, found, visible) = (list(0)?, list(1)?, list(2)?);
        let own = plan.batches.iter().filter(|b| skip && b.view == 0);
        let longest = own.map(|b| b.first[2] + b.most[2]).max().unwrap_or(1);
        let bytes = longest.max(1) * HIDDEN;
        let hidden = lists.hidden.fit(device, bytes, U::empty())?;
        let own = plan.batches.iter();
        let own = own.filter(|b| {
            let material = materials[b.model].get(b.mesh);
            matches!(material, Some(Material::Pipelines(_)))
        });
        let longest = own.map(|b| b.first[0] + b.most[0]).max();
        let table = match pipelines.placement_stride {
            Some(stride) => {
                anyhow::ensure!(
                    stride > 0 && stride.is_multiple_of(4),
                    "invalid placement stride"
                );
                let size = longest
                    .unwrap_or(1)
                    .max(1)
                    .checked_mul(u64::from(stride))
                    .ok_or_else(|| anyhow::anyhow!("placement table too large"))?;
                Some(lists.table.fit(device, size, U::empty())?)
            }
            None => {
                anyhow::ensure!(
                    longest.is_none(),
                    "pipeline materials need a placement table"
                );
                None
            }
        };

        // Bind one row of `uniform` at a time. A dynamic offset picks it.
        let bind = |uniform: &w::Buffer,
                    layout: &w::BindGroupLayout,
                    buffers: &[(u32, &w::Buffer)],
                    pyramid| {
            let batch = w::BindGroupEntry {
                binding: 0,
                resource: range(uniform, size_of::<Batch>() as u64),
            };
            let pyramid = Option::map(pyramid, |view| w::BindGroupEntry {
                binding: 11,
                resource: w::BindingResource::TextureView(view),
            });
            let entries: Vec<_> = std::iter::once(batch)
                .chain(buffers.iter().map(whole))
                .chain(pyramid)
                .collect();
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("LODlets meshlets"),
                layout,
                entries: &entries,
            })
        };
        let pyramid = uploads.last.pyramid.as_ref();
        let pyramid = Some(pyramid.map_or(&pipelines.blank, |p| &p.all));
        let own = [(1, &counts), (2, &placed), (3, &found), (4, &visible)];
        let (rows, starts, hidden) = ((5, &batches), (12, &starts), (10, &hidden));
        let commands = (15, &calls);
        let mut places = vec![own[0], own[1], rows, (7, &pairs), (8, &items), (9, shares)];
        if let Some(table) = &table {
            places.push((13, table));
        }
        let stages: [(&[_], _); 5] = [
            (&places, None),
            (&[own[0], own[1], own[2], rows, starts], None),
            (&[own[0], own[1], own[2], own[3], hidden], pyramid),
            (&[own[0], own[1], own[3], hidden], pyramid),
            (
                &[own[0], own[1], own[3], starts, commands, (16, &indices)],
                None,
            ),
        ];
        Ok(Some(Self {
            pick: std::array::from_fn(|k| {
                let (buffers, pyramid) = stages[k];
                bind(&run_rows, &pipelines.pick[k].frame, buffers, pyramid)
            }),
            plan: bind(
                &run_rows,
                &pipelines.plan[0].frame,
                &[
                    own[0],
                    rows,
                    (6, &steps),
                    starts,
                    (14, &run_rows),
                    commands,
                    (17, &asked),
                ],
                None,
            ),
            spread,
            bindings: bind(
                &batches,
                &pipelines.frame,
                &[(1, &placed), (2, &visible), (3, objects)],
                None,
            ),
            table: table.as_ref().map(|table| {
                device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("LODlets material meshlets"),
                    layout: &pipelines.table,
                    entries: &[
                        whole(&(0, table)),
                        w::BindGroupEntry {
                            binding: 1,
                            resource: range(&batches, size_of::<Batch>() as u64),
                        },
                        whole(&(2, &placed)),
                        whole(&(3, &visible)),
                    ],
                })
            }),
            empty: device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &pipelines.plan[0].mesh,
                entries: &[],
            }),
            draws,
            runs,
            rounds,
            skip: skip && plan.batches.iter().any(|b| b.view == 0),
            uploaded,
            counts,
            calls,
            steps,
            indices,
            asked,
        }))
    }

    /// Records camera and shadow draws. If [`Self::skips`] is true, draw the remaining
    /// objects that can hide meshlets, update depth, then call [`Self::record_hidden`].
    ///
    /// Let `target` open a render pass for the requested view, possibly several times. For
    /// shadow maps, its last argument tells whether the pass draws objects that move. They never
    /// share a pass with those that stay still. Use `see` to refresh [`Uploads::last`] with the
    /// depth drawn so far.
    ///
    /// Panics if something has a [`PipelineMaterial`] but [`Bindings::materials`] is `None`.
    pub fn record(
        &self,
        (device, pipelines): (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        views: Views,
        target: impl for<'e> Fn(&'e mut w::CommandEncoder, usize, bool) -> w::RenderPass<'e>,
        see: impl Fn(&mut w::CommandEncoder),
    ) {
        encoder.clear_buffer(&self.counts, 0, None);
        encoder.clear_buffer(&self.asked, 0, None);
        if let Some((group, jobs)) = &self.spread {
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("LODlets list crowds"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, group, &[]);
            for (pipeline, &count) in pipelines.spread.iter().zip(jobs) {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(count.min(ROW), count.div_ceil(ROW), 1);
            }
        }
        for (r, round) in self.rounds.iter().enumerate() {
            self.choose(pipelines, encoder, round);
            let mut start = round.batches.start;
            let together =
                |a: &Draw, b: &Draw| a.view == b.view && (a.view == 0 || a.moves == b.moves);
            for own in self.draws[round.batches.clone()].chunk_by(together) {
                let rows = start..start + own.len();
                start = rows.end;
                let mut pass = target(encoder, own[0].view, own[0].moves);
                self.draw(device, pipelines, &mut pass, rows, views);
            }

            // Recheck hidden meshlets before the next round overwrites the lists.
            if self.skip && r + 1 < self.rounds.len() && !self.camera(round).is_empty() {
                see(encoder);
                self.draw_hidden((device, pipelines), encoder, round, views, &target);
            }
        }
    }

    /// Bytes copied to the GPU for this frame.
    pub fn uploaded(&self) -> u64 {
        self.uploaded
    }

    /// Whether to call [`Self::record_hidden`] after the first draw.
    pub fn skips(&self) -> bool {
        self.skip
    }

    /// Rechecks the final round against this frame's depth and draws newly visible meshlets.
    /// Update [`Uploads::last`] with everything drawn so far before calling this.
    /// Pass the same bindings and target as for [`Self::record`].
    pub fn record_hidden(
        &self,
        shared: (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        views: Views,
        target: impl for<'e> Fn(&'e mut w::CommandEncoder, usize, bool) -> w::RenderPass<'e>,
    ) {
        if let Some(round) = self.rounds.last() {
            self.draw_hidden(shared, encoder, round, views, &target);
        }
    }

    /// Returns the camera batches. All shadow batches must precede them in each round.
    fn camera(&self, round: &Round) -> Range<usize> {
        let rows = round.batches.clone();
        let shadows = self.draws[rows.clone()].iter().filter(|d| d.view > 0);
        rows.start + shadows.count()..rows.end
    }

    fn draw_hidden(
        &self,
        (device, pipelines): (&w::Device, &Pipelines),
        encoder: &mut w::CommandEncoder,
        round: &Round,
        views: Views,
        target: &impl for<'e> Fn(&'e mut w::CommandEncoder, usize, bool) -> w::RenderPass<'e>,
    ) {
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("LODlets find hidden meshlets"),
            timestamp_writes: None,
        });
        let rows = self.camera(round);
        // The camera's runs come last.
        let shadows = round.runs.clone();
        let shadows = shadows.filter(|&r| (self.runs[r].first_batch as usize) < rows.start);
        let runs = round.runs.start + shadows.count()..round.runs.end;
        self.stage(pipelines, &mut pass, 3, runs.clone());
        self.plan(pipelines, &mut pass, 4, &runs);
        self.stage(pipelines, &mut pass, 4, runs);
        drop(pass);
        let mut pass = target(encoder, 0, false);
        self.draw(device, pipelines, &mut pass, rows, views);
    }

    /// Draws one view's batches.
    fn draw(
        &self,
        device: &w::Device,
        pipelines: &Pipelines,
        pass: &mut w::RenderPass,
        rows: Range<usize>,
        views: Views,
    ) {
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint32);
        for i in rows {
            let draw = &self.draws[i];
            let shadow = draw.view > 0;
            let mesh = &draw.model.list[draw.mesh];
            // One of these has nothing to draw, unless some meshlets don't fit in the index buffer.
            let call = |pass: &mut w::RenderPass| {
                let row = CALLS * i as u64;
                if mesh.batch.flags & UNINDEXED == 0 {
                    pass.draw_indexed_indirect(&self.calls, row);
                }
                pass.draw_indirect(&self.calls, row + PLAIN);
            };

            let shader = match &draw.shading {
                Shading::Nothing => continue,
                Shading::Shader(shader) => shader,
                Shading::Pipeline(pipeline, group) => {
                    let first = views.bindings.materials;
                    let first = first.expect("these materials need `Bindings::materials`");
                    pass.set_pipeline(pipeline);
                    match draw.view.checked_sub(1) {
                        Some(light) => {
                            pass.set_bind_group(0, first[1], &[views.bindings.lights[light]]);
                        }
                        None => pass.set_bind_group(0, first[0], &views.bindings.offsets),
                    }
                    pass.set_bind_group(1, &mesh.shape, &[]);
                    pass.set_bind_group(
                        2,
                        self.table.as_ref().expect("pipeline placement table"),
                        &[offset(i)],
                    );
                    pass.set_bind_group(3, group, &[]);
                    call(pass);
                    continue;
                }
            };

            if !shadow {
                pass.set_bind_group(2, views.own, &views.bindings.offsets);
            }
            let kind = Kind {
                fades: draw.fades,
                ..mesh.kind
            };
            pass.set_pipeline(pipelines.draw(device, shader, shadow, kind));
            pass.set_bind_group(0, &self.bindings, &[offset(i)]);
            pass.set_bind_group(1, &mesh.draw, &[]);
            if let Some(own) = &shader.program.resources {
                pass.set_bind_group(3, &own.group, &[]);
            }
            call(pass);
        }
    }

    /// Runs planning stage `k` for the specified runs.
    fn plan(
        &self,
        pipelines: &Pipelines,
        pass: &mut w::ComputePass,
        k: usize,
        runs: &Range<usize>,
    ) {
        pass.set_pipeline(&pipelines.plan[k].pipeline);
        pass.set_bind_group(0, &self.plan, &[offset(runs.start)]);
        pass.set_bind_group(1, &self.empty, &[]);
        pass.dispatch_workgroups(runs.len() as u32, 1, 1);
    }

    /// Runs selection stage `k` for the specified runs.
    fn stage(
        &self,
        pipelines: &Pipelines,
        pass: &mut w::ComputePass,
        k: usize,
        runs: impl Iterator<Item = usize>,
    ) {
        pass.set_pipeline(&pipelines.pick[k].pipeline);
        for r in runs {
            let run = &self.runs[r];
            let draw = &self.draws[run.first_batch as usize];
            let tables = draw.model.list[draw.mesh].tables;
            pass.set_bind_group(0, &self.pick[k], &[offset(r)]);
            pass.set_bind_group(1, &draw.model.tables[tables][k], &[]);
            match k.checked_sub(1) {
                // Pack several items into one workgroup when each has only a few placements.
                None => {
                    let groups = run.items.div_ceil(CHUNK as u32 / run.lanes);
                    pass.dispatch_workgroups(groups.min(ROW), groups.div_ceil(ROW), 1);
                }
                Some(step) => {
                    let start = STEPS * r as u64 + STEP * step as u64;
                    pass.dispatch_workgroups_indirect(&self.steps, start);
                }
            }
        }
    }

    /// Buffer and byte length of this frame's counts. Copy them after recording all draws and
    /// pass them to [`Totals::read`].
    pub fn counts(&self) -> (&w::Buffer, u64) {
        (&self.counts, COUNTS * self.draws.len() as u64)
    }

    /// The number of draw calls for each batch, in the order of [`Plan::batches`]. It is zero for
    /// batches that draw nothing because their material casts no shadows.
    pub fn draw_calls(&self) -> impl Iterator<Item = usize> {
        self.draws.iter().map(|draw| {
            if matches!(draw.shading, Shading::Nothing) {
                return 0;
            }
            // Draw with the index buffer and without it, and again after the second check.
            let flags = draw.model.list[draw.mesh].batch.flags;
            let parts = if flags & UNINDEXED == 0 { 2 } else { 1 };
            parts * if self.skip && draw.view == 0 { 2 } else { 1 }
        })
    }

    /// One flag per batch in the order of [`Self::counts`], true for shadow maps.
    pub fn shadows(&self) -> Vec<bool> {
        self.draws.iter().map(|d| d.view > 0).collect()
    }

    /// Selects meshlets for one round. Plans the next step after each stage.
    fn choose(&self, pipelines: &Pipelines, encoder: &mut w::CommandEncoder, round: &Round) {
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("LODlets choose meshlets"),
            timestamp_writes: None,
        });
        for k in 0..3 {
            self.stage(pipelines, &mut pass, k, round.runs.clone());
            self.plan(pipelines, &mut pass, k, &round.runs);
        }
        self.stage(pipelines, &mut pass, 4, round.runs.clone());
        if self.skip {
            self.plan(pipelines, &mut pass, 3, &round.runs);
        }
    }
}

/// Starts a render pass that draws to part of an image.
pub fn begin<'e>(
    encoder: &'e mut w::CommandEncoder,
    pass: &w::RenderPassDescriptor,
    viewport: UVec4,
) -> w::RenderPass<'e> {
    let mut pass = encoder.begin_render_pass(pass);
    let [x, y, width, height] = viewport.to_array().map(|v| v as f32);
    pass.set_viewport(x, y, width, height, 0., 1.);
    pass
}

fn offset(batch: usize) -> u32 {
    (batch * size_of::<Batch>()) as u32
}

/// Binds the camera's current and last view. Pass the buffers of
/// [`Targets`](crate::buffer::Targets).
pub fn bind_views(
    device: &w::Device,
    pipelines: &Pipelines,
    view: &w::Buffer,
    previous: &w::Buffer,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("LODlets meshlets"),
        layout: &pipelines.views,
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: range(view, VIEW),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: range(previous, PREVIOUS),
            },
        ],
    })
}

/// Meshlet totals over a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    /// Meshlets drawn for the camera and for shadows.
    pub drawn: [u64; 2],
    /// Meshlets still hidden after the second check.
    pub hidden: u64,
    /// Meshlets drawn only after the second check.
    pub late: u64,
    /// Entries dropped because the selection lists were full.
    pub missed: u64,
    /// Triangles in all the meshlets drawn.
    pub triangles: u64,
    /// Those that came from an index buffer, which draws large scenes faster. The first frames
    /// of a large scene use it for fewer triangles.
    pub indexed: u64,
}

impl Totals {
    /// Adds up the counts from [`Frame::counts`] at the start of `words`, using the flags from
    /// [`Frame::shadows`]. Also returns the remaining words. Panics if there are too few.
    pub fn read<'a>(words: &'a [u32], shadows: &[bool]) -> (Self, &'a [u32]) {
        const WORDS: usize = COUNTS as usize / 4;
        let (rows, rest) = words.split_at(WORDS * shadows.len());
        let mut totals = Self::default();
        for (row, &shadow) in rows.as_chunks::<WORDS>().0.iter().zip(shadows) {
            let [drawn, missed, hidden, late] = [0, 4, 5, 6].map(|i| u64::from(row[i]));
            totals.drawn[usize::from(shadow)] += drawn + late;
            totals.hidden += hidden;
            totals.late += late;
            totals.missed += missed;
            totals.triangles += u64::from(row[7]) + u64::from(row[8]);
            totals.indexed += u64::from(row[9]);
        }
        // The first batch of a run counts the hidden meshlets of the others too.
        totals.hidden -= totals.late;
        (totals, rest)
    }
}
