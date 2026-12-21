//! Attachment formats, schedule and view layouts are specific to Bevy 0.20.
use crate::{
    VoxletExperiment,
    cluster_table::ClusterTable,
    cull::{Culling, Tiles},
    experiment::Layout,
    prepare::{Batch, Cache},
};
use bevy::{
    app::SubApp,
    core_pipeline::{
        Core3d, Core3dSystems as S,
        core_3d::CORE_3D_DEPTH_FORMAT,
        deferred::{
            DEFERRED_LIGHTING_PASS_ID_FORMAT, DEFERRED_PREPASS_FORMAT,
            copy_lighting_id::copy_deferred_lighting_id,
        },
        prepass::{
            MOTION_VECTOR_PREPASS_FORMAT, NORMAL_PREPASS_FORMAT, PreviousViewUniformOffset,
            PreviousViewUniforms, ViewPrepassTextures,
        },
    },
    pbr::{LATE_SHADOW_PASS, ShadowView, ViewLightEntities, per_view_shadow_pass},
    prelude::{Commands, Entity, IntoScheduleConfigs, Msaa, Query, Res, Resource, default},
    render::{
        RenderStartup,
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::{ExtractedView, ViewDepthStencilTexture, ViewUniformOffset, ViewUniforms},
    },
};
use std::sync::OnceLock;
use wgpu::{self as w, TextureFormat as F};

pub(crate) fn install(app: &mut SubApp) {
    app.add_systems(RenderStartup, init).add_systems(
        Core3d,
        draw.after(S::Prepass)
            .after(per_view_shadow_pass::<LATE_SHADOW_PASS>)
            .before(copy_deferred_lighting_id),
    );
}
#[derive(Clone, Copy, PartialEq)]
enum Selection {
    PerStep,
    PerRegion,
    Table,
    List { masked: bool },
    Visibility { masked: bool },
    Resolve,
    Query,
}
#[derive(Resource)]
struct Pipelines {
    shader: w::ShaderModule,
    render: [[OnceLock<w::RenderPipeline>; 32]; 3],
    masks: [OnceLock<w::ComputePipeline>; 3],
    #[cfg(feature = "cut-study")]
    hierarchy: OnceLock<w::ShaderModule>,
    cuts: OnceLock<w::ShaderModule>,
    local: OnceLock<w::ShaderModule>,
    indexed: [OnceLock<w::ShaderModule>; 2],
    counted: bool,
    table: OnceLock<ClusterTable>,
    table_source: &'static str,
    cull: OnceLock<Culling>,
    bin: OnceLock<[w::ComputePipeline; 2]>,
    composite: OnceLock<w::RenderPipeline>,
}
fn init(mut commands: Commands, d: Res<RenderDevice>) {
    let dev = d.wgpu_device();
    let pipelines = Pipelines {
        shader: dev.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets"),
            source: w::ShaderSource::Wgsl(voxlets_shaders::RENDER.into()),
        }),
        table: default(),
        table_source: voxlets_shaders::TABLE,
        render: default(),
        masks: default(),
        indexed: default(),
        counted: false,
        cuts: default(),
        #[cfg(feature = "cut-study")]
        hierarchy: default(),
        local: default(),
        cull: default(),
        bin: default(),
        composite: default(),
    };
    for camera in [true, false] {
        pipelines.get(
            dev,
            camera,
            (Layout::Regular, 0),
            false,
            false,
            Selection::PerStep,
        );
    }
    commands.insert_resource(pipelines);
}

impl Pipelines {
    fn table(&self, dev: &w::Device) -> &ClusterTable {
        self.table
            .get_or_init(|| ClusterTable::new(dev, self.table_source))
    }
    fn get(
        &self,
        dev: &w::Device,
        camera: bool,
        (layout, decoder): (Layout, usize),
        clip: bool,
        tiles: bool,
        selection: Selection,
    ) -> &w::RenderPipeline {
        let (index, vertex, name) = match (layout, camera) {
            (Layout::Regular, true) if selection == Selection::Resolve => {
                (31, "resolve_bounds", "resolve_visible")
            }
            (Layout::Regular, true) if matches!(selection, Selection::Visibility { .. }) => (
                27 + 2 * usize::from(selection == Selection::Visibility { masked: true })
                    + usize::from(clip),
                "scene_bounds",
                if clip {
                    "clipped_visibility"
                } else {
                    "scene_visibility"
                },
            ),
            (Layout::Regular, _)
                if matches!(selection, Selection::List { .. } | Selection::Query) =>
            {
                (
                    if matches!(selection, Selection::List { masked: true }) {
                        24 + usize::from(!camera) + 2 * usize::from(camera && !clip)
                    } else if camera && !clip {
                        18 + usize::from(selection == Selection::Query)
                    } else {
                        12 + usize::from(!camera) + 2 * usize::from(selection == Selection::Query)
                    },
                    "scene_bounds",
                    if camera && !clip {
                        "unclipped_scene_camera"
                    } else if camera {
                        "scene_camera"
                    } else {
                        "scene_shadow"
                    },
                )
            }
            (Layout::Regular, true) if tiles => (0, "tile_bounds", "clipped"),
            (Layout::Regular, true) if clip => (1, "bounds", "clipped"),
            (Layout::Regular, true) => (2, "bounds", "camera"),
            (Layout::Regular, false) => (3, "bounds", "shadow"),
            (Layout::Clusters(_), true) if selection == Selection::PerRegion => {
                (8, "bounds", "camera")
            }
            (Layout::Clusters(_), false) if selection == Selection::PerRegion => {
                (9, "bounds", "shadow")
            }
            (Layout::Clusters(_), true) if selection == Selection::Table => {
                (10, "bounds", "camera")
            }
            (Layout::Clusters(_), false) if selection == Selection::Table => {
                (11, "bounds", "shadow")
            }
            (Layout::Clusters(_), true) => (4, "bounds", "camera"),
            (Layout::Clusters(_), false) => (5, "bounds", "shadow"),
            (Layout::Splat, true) => (6, "splat_bounds", "splat_camera"),
            (Layout::Splat, false) => (7, "splat_bounds", "splat_shadow"),
            #[cfg(feature = "cut-study")]
            (Layout::Hierarchy, true) if !clip => (21, "bounds", "camera"),
            #[cfg(feature = "cut-study")]
            (Layout::Hierarchy, true) => (22, "bounds", "clipped"),
            #[cfg(feature = "cut-study")]
            (Layout::Hierarchy, false) => (23, "bounds", "shadow"),
            (Layout::Cuts(_), true) if !clip => (20, "bounds", "camera"),
            (Layout::Cuts(_), true) => (16, "bounds", "clipped"),
            (Layout::Cuts(_), false) => (17, "bounds", "shadow"),
        };
        self.render[decoder][index].get_or_init(|| {
            let cut_shader = match layout {
                Layout::Cuts(_) => Some((
                    &self.cuts,
                    voxlets_shaders::CUTS,
                    voxlets_shaders::CUTS_COUNTED,
                )),
                #[cfg(feature = "cut-study")]
                Layout::Hierarchy => Some((
                    &self.hierarchy,
                    voxlets_shaders::HIERARCHY,
                    voxlets_shaders::HIERARCHY_COUNTED,
                )),
                _ => None,
            };
            let shader = if matches!(
                selection,
                Selection::List { .. }
                    | Selection::Visibility { .. }
                    | Selection::Resolve
                    | Selection::Query
            ) {
                let query = selection == Selection::Query;
                self.indexed[usize::from(query)].get_or_init(|| {
                    let source = match (query, self.counted) {
                        (true, true) => voxlets_shaders::QUERY_COUNTED,
                        (true, false) => voxlets_shaders::QUERY,
                        (false, true) => voxlets_shaders::LISTS_COUNTED,
                        (false, false) => voxlets_shaders::LISTS,
                    };
                    dev.create_shader_module(w::ShaderModuleDescriptor {
                        label: Some("Voxlets scene traversal"),
                        source: w::ShaderSource::Wgsl(source.into()),
                    })
                })
            } else if let Some((slot, regular, counted)) = cut_shader {
                slot.get_or_init(|| {
                    dev.create_shader_module(w::ShaderModuleDescriptor {
                        label: Some("Voxlets precomputed cuts"),
                        source: w::ShaderSource::Wgsl(
                            (if self.counted { counted } else { regular }).into(),
                        ),
                    })
                })
            } else if selection == Selection::Table {
                &self.table(dev).shader
            } else if matches!(layout, Layout::Clusters(_)) {
                self.local.get_or_init(|| {
                    let source = if self.counted {
                        voxlets_shaders::LOCAL_COUNTED
                    } else {
                        voxlets_shaders::LOCAL
                    };
                    dev.create_shader_module(w::ShaderModuleDescriptor {
                        label: Some("Voxlets local selection"),
                        source: w::ShaderSource::Wgsl(source.into()),
                    })
                })
            } else {
                &self.shader
            };
            let (depth, formats): (F, &[F]) = if matches!(selection, Selection::Visibility { .. }) {
                (
                    CORE_3D_DEPTH_FORMAT,
                    &[F::Rg32Uint, MOTION_VECTOR_PREPASS_FORMAT],
                )
            } else if selection == Selection::Resolve {
                (
                    CORE_3D_DEPTH_FORMAT,
                    &[
                        DEFERRED_PREPASS_FORMAT,
                        DEFERRED_LIGHTING_PASS_ID_FORMAT,
                        NORMAL_PREPASS_FORMAT,
                    ],
                )
            } else if camera {
                (
                    CORE_3D_DEPTH_FORMAT,
                    &[
                        DEFERRED_PREPASS_FORMAT,
                        DEFERRED_LIGHTING_PASS_ID_FORMAT,
                        NORMAL_PREPASS_FORMAT,
                        MOTION_VECTOR_PREPASS_FORMAT,
                    ],
                )
            } else {
                (F::Depth32Float, &[])
            };
            let targets: Vec<_> = formats
                .iter()
                .map(|&format| {
                    Some(w::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: w::ColorWrites::ALL,
                    })
                })
                .collect();
            let mut constants = decoder_constants(decoder).to_vec();
            if matches!(
                selection,
                Selection::List { masked: true } | Selection::Visibility { masked: true }
            ) {
                constants.push(("4", 1.));
            }
            if matches!(layout, Layout::Clusters(_)) {
                constants.push(("0", 1.));
                if selection == Selection::PerRegion {
                    constants.push(("1", 1.));
                }
            }
            dev.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(name),
                layout: None,
                vertex: w::VertexState {
                    module: shader,
                    entry_point: Some(vertex),
                    compilation_options: default(),
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: shader,
                    entry_point: Some(name),
                    compilation_options: w::PipelineCompilationOptions {
                        constants: &constants,
                        ..default()
                    },
                    targets: &targets,
                }),
                primitive: default(),
                depth_stencil: (selection != Selection::Resolve).then_some(w::DepthStencilState {
                    format: depth,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: default(),
                    bias: default(),
                }),
                multisample: default(),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

fn decoder_constants(decoder: usize) -> &'static [(&'static str, f64)] {
    match decoder {
        2 => &[("2", 1.), ("3", 1.)],
        1 => &[("2", 1.)],
        _ => &[],
    }
}

#[derive(Clone, Copy)]
enum CameraPass<'a> {
    Combined,
    Visibility,
    Resolve(&'a w::TextureView),
}

#[derive(Clone, Copy)]
struct CameraBindings<'a> {
    pass: CameraPass<'a>,
    previous: &'a w::Buffer,
    offset: u32,
    depth: Option<&'a w::TextureView>,
    tiles: Option<&'a [Tiles]>,
}
fn uniform(b: &w::Buffer, offset: u32, size: u64) -> w::BindingResource<'_> {
    w::BindingResource::Buffer(w::BufferBinding {
        buffer: b,
        offset: offset.into(),
        size: w::BufferSize::new(size),
    })
}
struct Draw<'a> {
    method: VoxletExperiment,
    device: &'a w::Device,
    views: &'a w::Buffer,
    pipelines: &'a Pipelines,
    counters: Option<&'a VoxletWorkProbe>,
}
impl Draw<'_> {
    fn composite(&self, pass: &mut w::RenderPass, layer: &w::TextureView, view: &ExtractedView) {
        let dev = self.device;
        let pipeline = self.pipelines.composite.get_or_init(|| {
            let shader = dev.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("Voxlets shadow composition"),
                source: w::ShaderSource::Wgsl(voxlets_shaders::COMPOSITE.into()),
            });
            dev.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("Voxlets shadow composition"),
                layout: None,
                vertex: w::VertexState {
                    module: &shader,
                    entry_point: Some("triangle"),
                    compilation_options: default(),
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &shader,
                    entry_point: Some("composite"),
                    compilation_options: default(),
                    targets: &[],
                }),
                primitive: default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: F::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: default(),
                    bias: default(),
                }),
                multisample: default(),
                multiview_mask: None,
                cache: None,
            })
        });
        let group = dev.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets shadow composition"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: w::BindingResource::TextureView(layer),
            }],
        });
        pass.set_viewport(
            0.,
            0.,
            view.viewport.z as f32,
            view.viewport.w as f32,
            0.,
            1.,
        );
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }

    fn bin_instances(
        &self,
        e: &mut w::CommandEncoder,
        offset: u32,
        batch: &Batch,
        bins: &w::Buffer,
        order_grid: Option<[u32; 2]>,
    ) {
        let dev = self.device;
        let [bin, order] = self.pipelines.bin.get_or_init(|| {
            let module = dev.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("Voxlets tile lists"),
                source: w::ShaderSource::Wgsl(voxlets_shaders::BIN.into()),
            });
            ["bin_instances", "order_tiles"].map(|entry| {
                dev.create_compute_pipeline(&w::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: default(),
                    cache: None,
                })
            })
        });
        let group = |pipeline: &w::ComputePipeline| {
            dev.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets tile lists"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: uniform(self.views, offset, 496),
                    },
                    w::BindGroupEntry {
                        binding: 2,
                        resource: batch.instances.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 15,
                        resource: bins.as_entire_binding(),
                    },
                ],
            })
        };
        let mut pass = e.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets tile lists"),
            timestamp_writes: None,
        });
        pass.set_pipeline(bin);
        pass.set_bind_group(0, &group(bin), &[]);
        pass.dispatch_workgroups(batch.count.div_ceil(64), 1, 1);
        if let Some([x, y]) = order_grid {
            pass.set_pipeline(order);
            pass.set_bind_group(0, &group(order), &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
    }
    fn project_masks(
        &self,
        e: &mut w::CommandEncoder,
        offset: u32,
        batch: &Batch,
        words: &w::Buffer,
        [x, y]: [u32; 2],
        stamp: Option<w::ComputePassTimestampWrites>,
    ) {
        let dev = self.device;
        let pipeline = self.pipelines.masks[batch.decoder].get_or_init(|| {
            let module = dev.create_shader_module(w::ShaderModuleDescriptor {
                label: Some("Voxlets occupancy"),
                source: w::ShaderSource::Wgsl(voxlets_shaders::MASKS.into()),
            });
            dev.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("Voxlets project occupancy"),
                layout: None,
                module: &module,
                entry_point: Some("project_masks"),
                compilation_options: w::PipelineCompilationOptions {
                    constants: decoder_constants(batch.decoder),
                    ..default()
                },
                cache: None,
            })
        });
        let group = dev.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets occupancy"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform(self.views, offset, 496),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: batch.instances.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: batch.field.binding(),
                },
                w::BindGroupEntry {
                    binding: 9,
                    resource: words.as_entire_binding(),
                },
            ],
        });
        let mut pass = e.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("Voxlets project occupancy"),
            timestamp_writes: stamp,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }
    fn prepare_view(
        &self,
        e: &mut w::CommandEncoder,
        offset: u32,
        items: &[Batch],
        camera: bool,
        mask_stamp: Option<w::ComputePassTimestampWrites>,
    ) -> Option<Vec<Option<w::Buffer>>> {
        if let Some(batch) = items.first()
            && let Some(index) = &batch.index
        {
            if let Some(grid) = index.masks {
                self.project_masks(e, offset, batch, &index.words, grid, mask_stamp);
            }
            if let Some(tlas) = &index.tlas {
                e.build_acceleration_structures([], [tlas]);
            }
            if let Some(bins) = &index.bins {
                e.clear_buffer(&bins.buffer, 0, Some(bins.clear_bytes));
                self.bin_instances(e, offset, batch, &bins.buffer, index.order_grid);
            }
        }
        if !matches!(self.method, VoxletExperiment::ClusterTable { .. })
            || !items.iter().any(|b| b.cluster_count > 0)
        {
            return None;
        }
        let counter = self
            .counters
            .map(|c| if camera { &c.camera } else { &c.light });
        Some(self.pipelines.table(self.device).run(
            self.device,
            e,
            uniform(self.views, offset, 496),
            items,
            counter,
        ))
    }
    fn batches(
        &self,
        pass: &mut w::RenderPass,
        items: &[Batch],
        view: &ExtractedView,
        offset: u32,
        camera: Option<CameraBindings>,
        tables: Option<&[Option<w::Buffer>]>,
    ) {
        let [x, y, width, height] = view.viewport.to_array().map(|v| v as f32);
        pass.set_viewport(x, y, width, height, 0., 1.);
        for (i, item) in items.iter().enumerate() {
            let depth = camera.as_ref().and_then(|c| c.depth);
            let tile = camera.as_ref().and_then(|c| c.tiles).map(|v| &v[i]);
            let table = tables.and_then(|t| t[i].as_ref());
            let masked = item.index.as_ref().is_some_and(|i| i.masks.is_some());
            let selection = match (item.layout, self.method, table) {
                _ if matches!(camera.map(|c| c.pass), Some(CameraPass::Visibility)) => {
                    Selection::Visibility { masked }
                }
                _ if matches!(camera.map(|c| c.pass), Some(CameraPass::Resolve(_))) => {
                    Selection::Resolve
                }
                _ if item.index.as_ref().is_some_and(|i| i.tlas.is_some()) => Selection::Query,
                _ if item.index.is_some() => Selection::List { masked },
                (_, _, Some(_)) => Selection::Table,
                (
                    Layout::Clusters(_),
                    VoxletExperiment::CachedClusters { .. } | VoxletExperiment::ClusterTable { .. },
                    _,
                ) => Selection::PerRegion,
                _ => Selection::PerStep,
            };
            let pipeline = self.pipelines.get(
                self.device,
                camera.is_some(),
                (item.layout, item.decoder),
                depth.is_some(),
                tile.is_some(),
                selection,
            );
            let layout = pipeline.get_bind_group_layout(0);
            pass.set_pipeline(pipeline);
            let mut entries = vec![
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform(self.views, offset, 496),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: item.instances.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: item.field.binding(),
                },
            ];
            if let Some(c) = &camera
                && !matches!(c.pass, CameraPass::Resolve(_))
            {
                entries.push(w::BindGroupEntry {
                    binding: 1,
                    resource: uniform(c.previous, c.offset, 192),
                });
            }
            if let Some(d) = depth {
                entries.push(w::BindGroupEntry {
                    binding: 4,
                    resource: w::BindingResource::TextureView(d),
                });
            }
            if let Some(t) = tile {
                entries.push(w::BindGroupEntry {
                    binding: 5,
                    resource: t.list.as_entire_binding(),
                });
            }
            if let Some(t) = table {
                entries.push(w::BindGroupEntry {
                    binding: 8,
                    resource: t.as_entire_binding(),
                });
            }
            if let Some(index) = &item.index {
                entries.push(w::BindGroupEntry {
                    binding: 9,
                    resource: index.words.as_entire_binding(),
                });
                if let Some(CameraPass::Resolve(texture)) = camera.map(|c| c.pass) {
                    entries.push(w::BindGroupEntry {
                        binding: 13,
                        resource: w::BindingResource::TextureView(texture),
                    });
                } else if let Some(bins) = &index.bins {
                    entries.push(w::BindGroupEntry {
                        binding: 17,
                        resource: bins.buffer.as_entire_binding(),
                    });
                }
                if let Some(tlas) = &index.tlas {
                    entries.push(w::BindGroupEntry {
                        binding: 10,
                        resource: tlas.as_binding(),
                    });
                }
            }
            if let Some(parent) = &item.parent {
                entries.push(w::BindGroupEntry {
                    binding: 11,
                    resource: parent.binding(),
                });
            }
            if let Some(decisions) = &item.decisions {
                entries.push(w::BindGroupEntry {
                    binding: 12,
                    resource: decisions.as_entire_binding(),
                });
            }
            if let Some(cuts) = &item.cuts {
                entries.push(w::BindGroupEntry {
                    binding: 9,
                    resource: cuts.as_entire_binding(),
                });
            }
            if let Some(c) = self.counters
                && selection != Selection::Resolve
            {
                let buf = if camera.is_some() {
                    &c.camera
                } else {
                    &c.light
                };
                entries.push(w::BindGroupEntry {
                    binding: 6,
                    resource: buf.as_entire_binding(),
                });
            }
            let group = self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("Voxlets"),
                layout: &layout,
                entries: &entries,
            });
            pass.set_bind_group(0, &group, &[]);
            if selection == Selection::Resolve {
                pass.draw(0..6, 0..1);
            } else if let Some(index) = &item.index {
                pass.draw(0..6, 0..index.tiles);
            } else if let Some(t) = tile {
                pass.draw_indirect(&t.args, 0);
            } else {
                let quads = if item.layout == Layout::Splat {
                    item.occupied
                } else {
                    1
                };
                pass.draw(0..6 * quads, 0..item.count);
            }
        }
    }
}
#[derive(bevy::ecs::system::SystemParam)]
struct Resources<'w> {
    views: Res<'w, ViewUniforms>,
    previous: Res<'w, PreviousViewUniforms>,
    pipelines: Res<'w, Pipelines>,
    device: Res<'w, RenderDevice>,
    cache: Res<'w, Cache>,
    probe: Option<Res<'w, crate::VoxletPassProbe>>,
    counters: Option<Res<'w, VoxletWorkProbe>>,
}
type CameraData = (
    &'static ExtractedView,
    &'static ViewUniformOffset,
    &'static ViewDepthStencilTexture,
    Option<&'static ViewPrepassTextures>,
    Option<&'static PreviousViewUniformOffset>,
    Option<&'static ViewLightEntities>,
    &'static Msaa,
);
fn draw(
    camera: ViewQuery<CameraData>,
    shadows: Query<(&ShadowView, &ViewUniformOffset, &ExtractedView)>,
    resources: Resources,
    mut ctx: RenderContext,
) {
    let id: Entity = camera.entity();
    let (view, off, depth, pre, prev, lights, msaa) = camera.into_inner();
    if *msaa != Msaa::Off {
        return;
    }
    let (Some(pre), Some(prev)) = (pre, prev) else {
        return;
    };
    let (Some(deferred), Some(route), Some(normal), Some(motion), Some(snapshot)) = (
        &pre.deferred,
        &pre.deferred_lighting_pass_id,
        &pre.normal,
        &pre.motion_vectors,
        &pre.depth,
    ) else {
        return;
    };
    let (Some(views), Some(old)) = (
        resources.views.uniforms.buffer(),
        resources.previous.uniforms.buffer(),
    ) else {
        return;
    };
    let state = Draw {
        method: resources.cache.method,
        device: resources.device.wgpu_device(),
        views,
        pipelines: resources
            .counters
            .as_deref()
            .map_or(&*resources.pipelines, |c| &c.pipelines),
        counters: resources.counters.as_deref(),
    };
    let cache = &resources.cache;
    let e = ctx.command_encoder();
    if let Some(c) = state.counters {
        e.clear_buffer(&c.camera, 0, None);
        e.clear_buffer(&c.light, 0, None);
    }
    let probe = resources.probe.as_deref();
    let mut shadow_pairs = 0;
    let mut extra = [false; 4];
    let mask_stamp = |batches: &[Batch], slot: usize, recorded: &mut [bool; 4]| {
        if slot >= recorded.len()
            || !batches
                .first()
                .and_then(|b| b.index.as_ref())
                .is_some_and(|i| i.masks.is_some())
        {
            return None;
        }
        recorded[slot] = true;
        probe.map(|p| p.mask_stamp(slot as u32))
    };
    // Shadow visibility is independent of camera visibility.
    for &light in lights.into_iter().flat_map(|l| &l.lights) {
        let Ok((sv, offset, light_view)) = shadows.get(light) else {
            continue;
        };
        let layer = cache.shadows.get(light_view);
        let items = cache.draws.get(&light);
        if layer.is_none() && items.is_none() {
            continue;
        }
        let stamp = probe
            .filter(|_| shadow_pairs < 2)
            .map(|p| p.stamp(2 * shadow_pairs));
        let mask = items.and_then(|b| mask_stamp(b, 2 + shadow_pairs as usize, &mut extra));
        shadow_pairs = (shadow_pairs + 1).min(2);
        if let Some(layer) = layer {
            if let Some(items) = items {
                let tables = state.prepare_view(e, offset.offset, items, false, mask);
                let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
                    label: Some("Voxlets store static shadow layer"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                        view: &layer.depth,
                        depth_ops: Some(w::Operations {
                            load: w::LoadOp::Clear(0.),
                            store: w::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    ..default()
                });
                state.batches(
                    &mut pass,
                    items,
                    light_view,
                    offset.offset,
                    None,
                    tables.as_deref(),
                );
                drop(pass);
                layer.recorded();
            }
            let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("Voxlets compose shadow"),
                timestamp_writes: stamp,
                color_attachments: &[],
                depth_stencil_attachment: Some(
                    sv.depth_attachment.get_attachment(w::StoreOp::Store),
                ),
                ..default()
            });
            let [x, y, width, height] = layer.scissor;
            pass.set_scissor_rect(x, y, width, height);
            state.composite(&mut pass, &layer.depth, light_view);
        } else if let Some(items) = items {
            let tables = state.prepare_view(e, offset.offset, items, false, mask);
            let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("Voxlets shadow"),
                timestamp_writes: stamp,
                color_attachments: &[],
                depth_stencil_attachment: Some(
                    sv.depth_attachment.get_attachment(w::StoreOp::Store),
                ),
                ..default()
            });
            state.batches(
                &mut pass,
                items,
                light_view,
                offset.offset,
                None,
                tables.as_deref(),
            );
        }
    }
    let Some(items) = cache.draws.get(&id) else {
        return;
    };
    let clip = match cache.method {
        VoxletExperiment::Off => cache.settings.opaque_depth_clipping,
        VoxletExperiment::Tiles => true,
        _ => false,
    };
    let stop = if clip {
        pre.depth_only_view().map(|d| &**d)
    } else {
        None
    };
    let tiles = stop
        .filter(|_| cache.method == VoxletExperiment::Tiles)
        .and_then(|depth| {
            let cull = state
                .pipelines
                .cull
                .get_or_init(|| Culling::new(state.device));
            cull.run(
                state.device,
                e,
                uniform(views, off.offset, 496),
                depth,
                (
                    [view.viewport.z, view.viewport.w],
                    probe.map(|p| p.tile_stamp()),
                ),
                items,
            )
        });
    let tables = state.prepare_view(e, off.offset, items, true, mask_stamp(items, 1, &mut extra));
    let mut bindings = CameraBindings {
        pass: CameraPass::Combined,
        previous: old,
        offset: prev.offset,
        depth: stop,
        tiles: tiles.as_deref(),
    };
    if let Some(target) = items
        .first()
        .and_then(|b| b.index.as_ref())
        .and_then(|i| i.visibility.as_ref())
    {
        extra[0] = true;
        let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("Voxlets visibility"),
            timestamp_writes: probe.map(|p| p.stamp(12)),
            color_attachments: &[
                Some(w::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color::TRANSPARENT),
                        store: w::StoreOp::Store,
                    },
                }),
                Some(motion.get_attachment()),
            ],
            depth_stencil_attachment: Some(depth.get_attachment(w::StoreOp::Store)),
            ..default()
        });
        bindings.pass = CameraPass::Visibility;
        state.batches(&mut pass, items, view, off.offset, Some(bindings), None);
        bindings.pass = CameraPass::Resolve(target);
        bindings.depth = None;
    }
    let resolve = matches!(bindings.pass, CameraPass::Resolve(_));
    let colors = [
        Some(deferred.get_attachment()),
        Some(route.get_attachment()),
        Some(normal.get_attachment()),
        (!resolve).then(|| motion.get_attachment()),
    ];
    {
        let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("Voxlets camera"),
            timestamp_writes: probe.map(|p| p.stamp(4)),
            color_attachments: if resolve { &colors[..3] } else { &colors },
            depth_stencil_attachment: (!resolve).then(|| depth.get_attachment(w::StoreOp::Store)),
            ..default()
        });
        state.batches(
            &mut pass,
            items,
            view,
            off.offset,
            Some(bindings),
            tables.as_deref(),
        );
    }
    if let Some(p) = probe {
        p.boundary(state.device, e, pre, 6);
    }
    // Further passes sample this copy, not the live attachment.
    e.copy_texture_to_texture(
        depth.texture().as_image_copy(),
        snapshot.texture.texture.as_image_copy(),
        pre.size,
    );
    if let Some(p) = probe {
        p.boundary(state.device, e, pre, 8);
        p.finish(e, shadow_pairs, tiles.is_some(), extra);
    }
    if let Some(c) = state.counters {
        let n = VoxletWorkProbe::SIZE;
        e.copy_buffer_to_buffer(&c.camera, 0, &c.read, 0, n);
        e.copy_buffer_to_buffer(&c.light, 0, &c.read, n, n);
    }
}

/// One diagnostic frame with separate camera and aggregate shadow counters.
/// Install in the render world. Never use this instrumented variant for timings.
#[derive(Resource)]
pub struct VoxletWorkProbe {
    pipelines: Pipelines,
    camera: w::Buffer,
    light: w::Buffer,
    read: w::Buffer,
}

impl VoxletWorkProbe {
    const SIZE: u64 = 8 * 4;
    pub fn new(d: &w::Device) -> Self {
        use w::BufferUsages as U;
        let buffer = |size, usage| {
            d.create_buffer(&w::BufferDescriptor {
                label: Some("Voxlets work counters"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let counters = || buffer(Self::SIZE, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        Self {
            pipelines: Pipelines {
                shader: d.create_shader_module(w::ShaderModuleDescriptor {
                    label: Some("Voxlets counted"),
                    source: w::ShaderSource::Wgsl(voxlets_shaders::COUNTED.into()),
                }),
                table: default(),
                table_source: voxlets_shaders::TABLE_COUNTED,
                render: default(),
                masks: default(),
                indexed: default(),
                counted: true,
                cuts: default(),
                #[cfg(feature = "cut-study")]
                hierarchy: default(),
                local: default(),
                cull: default(),
                bin: default(),
                composite: default(),
            },
            camera: counters(),
            light: counters(),
            read: buffer(Self::SIZE * 2, U::COPY_DST | U::MAP_READ),
        }
    }
    /// Two groups of eight u32 counters, camera then shadows. The columns
    /// are rays, grid or cell intersections, steps, empty skips, steps on
    /// the coarse grid, candidate hits, rasterized splat fragments and
    /// cluster decisions. Table mode includes all precomputed decisions.
    pub fn readback(&self) -> &w::Buffer {
        &self.read
    }
}
