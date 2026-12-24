//! Render target formats, pass order and view layouts must match the Bevy revision in `Cargo.toml`.
use crate::prepare::{Batch, Cache, Layout};
use bevy::{
    app::SubApp,
    camera::MainPassResolutionOverride,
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
    math::{UVec2, UVec4, Vec4Swizzles},
    pbr::{LATE_SHADOW_PASS, ShadowView, ViewLightEntities, per_view_shadow_pass},
    prelude::{
        Commands, Entity, IntoScheduleConfigs, Msaa, Query, Res, Resource, SystemSet, default,
    },
    render::{
        RenderStartup,
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::{ExtractedView, ViewDepthStencilTexture, ViewUniformOffset, ViewUniforms},
    },
};
use std::sync::OnceLock;
use wgpu::{self as w, TextureFormat as F};

/// Number of bytes to bind from Bevy's view uniform to cover all fields the shaders read.
pub(crate) const VIEW: u64 = 512;

/// Draw meshlets before this set so voxel rays can stop at their depth.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DrawVoxels;

pub(crate) fn install(app: &mut SubApp) {
    app.add_systems(RenderStartup, init).add_systems(
        Core3d,
        draw.in_set(DrawVoxels)
            .after(S::Prepass)
            .after(per_view_shadow_pass::<LATE_SHADOW_PASS>)
            .before(copy_deferred_lighting_id),
    );
}
#[derive(Clone, Copy, PartialEq)]
enum Selection {
    Direct,
    List { masked: bool },
    Visibility { masked: bool },
    Resolve,
    Query,
}
#[derive(Resource)]
struct Pipelines {
    shader: w::ShaderModule,
    render: [[OnceLock<w::RenderPipeline>; 23]; 3],
    masks: [OnceLock<w::ComputePipeline>; 3],
    #[cfg(feature = "cut-study")]
    hierarchy: OnceLock<w::ShaderModule>,
    cuts: OnceLock<w::ShaderModule>,
    indexed: [OnceLock<w::ShaderModule>; 2],
    counted: bool,
    bin: OnceLock<[w::ComputePipeline; 2]>,
    composite: Composite,
}
fn init(mut commands: Commands, d: Res<RenderDevice>) {
    let dev = d.wgpu_device();
    let pipelines = Pipelines {
        shader: dev.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("Voxlets"),
            source: w::ShaderSource::Wgsl(voxlets_shaders::RENDER.into()),
        }),
        render: default(),
        masks: default(),
        indexed: default(),
        counted: false,
        cuts: default(),
        #[cfg(feature = "cut-study")]
        hierarchy: default(),
        bin: default(),
        composite: default(),
    };
    for camera in [true, false] {
        pipelines.get(dev, camera, (Layout::Regular, 0), false, Selection::Direct);
    }
    commands.insert_resource(pipelines);
}

impl Pipelines {
    fn get(
        &self,
        dev: &w::Device,
        camera: bool,
        (layout, decoder): (Layout, usize),
        clip: bool,
        selection: Selection,
    ) -> &w::RenderPipeline {
        // Six families share three passes each (camera, clipped camera,
        // shadow). Visibility has two camera passes per mask mode. The
        // material resolve has just one. Decoder variants live separately.
        let pass = if camera { usize::from(clip) } else { 2 };
        let (index, vertex, name) = match selection {
            Selection::Direct => {
                let family = match layout {
                    Layout::Regular => 0,
                    Layout::Cuts => 1,
                    #[cfg(feature = "cut-study")]
                    Layout::Hierarchy => 2,
                };
                (
                    3 * family + pass,
                    "bounds",
                    ["camera", "clipped", "shadow"][pass],
                )
            }
            Selection::List { .. } | Selection::Query => {
                let family = match selection {
                    Selection::List { masked: false } => 3,
                    Selection::List { masked: true } => 4,
                    _ => 5,
                };
                (
                    3 * family + pass,
                    "scene_bounds",
                    ["unclipped_scene_camera", "scene_camera", "scene_shadow"][pass],
                )
            }
            Selection::Visibility { masked } => (
                18 + 2 * usize::from(masked) + usize::from(clip),
                "scene_bounds",
                if clip {
                    "clipped_visibility"
                } else {
                    "scene_visibility"
                },
            ),
            Selection::Resolve => (22, "resolve_bounds", "resolve_visible"),
        };
        self.render[decoder][index].get_or_init(|| {
            let cut_shader = match layout {
                Layout::Cuts => Some((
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
}
fn uniform(b: &w::Buffer, offset: u32, size: u64) -> w::BindingResource<'_> {
    w::BindingResource::Buffer(w::BufferBinding {
        buffer: b,
        offset: offset.into(),
        size: w::BufferSize::new(size),
    })
}
struct Draw<'a> {
    device: &'a w::Device,
    views: &'a w::Buffer,
    pipelines: &'a Pipelines,
    counters: Option<&'a VoxletWorkProbe>,
}
/// Adds a stored shadow layer to a shadow map.
#[derive(Default)]
pub(crate) struct Composite(OnceLock<w::RenderPipeline>);

impl Composite {
    /// Compiles the pipeline once. Call before the first draw to avoid compiling during it.
    pub fn warm(&self, dev: &w::Device) -> &w::RenderPipeline {
        self.0.get_or_init(|| {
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
        })
    }

    /// Pass a layer the same size as the shadow map and give its dimensions in pixels.
    /// Empty texels leave the existing shadow depth unchanged.
    pub fn draw(
        &self,
        dev: &w::Device,
        pass: &mut w::RenderPass,
        layer: &w::TextureView,
        size: UVec2,
    ) {
        let pipeline = self.warm(dev);
        let group = dev.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets shadow composition"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[w::BindGroupEntry {
                binding: 0,
                resource: w::BindingResource::TextureView(layer),
            }],
        });
        pass.set_viewport(0., 0., size.x as f32, size.y as f32, 0., 1.);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

impl Draw<'_> {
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
                        resource: uniform(self.views, offset, VIEW),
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
                    resource: uniform(self.views, offset, VIEW),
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
        mask_stamp: Option<w::ComputePassTimestampWrites>,
    ) {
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
    }
    fn batches(
        &self,
        pass: &mut w::RenderPass,
        items: &[Batch],
        viewport: UVec4,
        offset: u32,
        camera: Option<CameraBindings>,
    ) {
        let [x, y, width, height] = viewport.to_array().map(|v| v as f32);
        pass.set_viewport(x, y, width, height, 0., 1.);
        for item in items {
            let depth = camera.as_ref().and_then(|c| c.depth);
            let masked = item.index.as_ref().is_some_and(|i| i.masks.is_some());
            let selection = match camera.map(|c| c.pass) {
                Some(CameraPass::Visibility) => Selection::Visibility { masked },
                Some(CameraPass::Resolve(_)) => Selection::Resolve,
                _ if item.index.as_ref().is_some_and(|i| i.tlas.is_some()) => Selection::Query,
                _ if item.index.is_some() => Selection::List { masked },
                _ => Selection::Direct,
            };
            let pipeline = self.pipelines.get(
                self.device,
                camera.is_some(),
                (item.layout, item.decoder),
                depth.is_some(),
                selection,
            );
            let layout = pipeline.get_bind_group_layout(0);
            pass.set_pipeline(pipeline);
            let mut entries = vec![
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform(self.views, offset, VIEW),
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
            } else {
                pass.draw(0..6, 0..item.count);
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
    Option<&'static MainPassResolutionOverride>,
);
fn draw(
    camera: ViewQuery<CameraData>,
    shadows: Query<(&ShadowView, &ViewUniformOffset, &ExtractedView)>,
    resources: Resources,
    mut ctx: RenderContext,
) {
    let id: Entity = camera.entity();
    let (view, off, depth, pre, prev, lights, msaa, resolution) = camera.into_inner();
    if *msaa != Msaa::Off {
        return;
    }
    let viewport = view.main_pass_viewport(resolution);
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
                state.prepare_view(e, offset.offset, items, mask);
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
                state.batches(&mut pass, items, light_view.viewport, offset.offset, None);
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
            let size = light_view.viewport.zw();
            let composite = &state.pipelines.composite;
            composite.draw(state.device, &mut pass, &layer.depth, size);
        } else if let Some(items) = items {
            state.prepare_view(e, offset.offset, items, mask);
            let mut pass = e.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("Voxlets shadow"),
                timestamp_writes: stamp,
                color_attachments: &[],
                depth_stencil_attachment: Some(
                    sv.depth_attachment.get_attachment(w::StoreOp::Store),
                ),
                ..default()
            });
            state.batches(&mut pass, items, light_view.viewport, offset.offset, None);
        }
    }
    let Some(items) = cache.draws.get(&id) else {
        return;
    };
    let clip = cache.settings.opaque_depth_clipping;
    let stop = if clip {
        pre.depth_only_view().map(|d| &**d)
    } else {
        None
    };
    state.prepare_view(e, off.offset, items, mask_stamp(items, 1, &mut extra));
    let mut bindings = CameraBindings {
        pass: CameraPass::Combined,
        previous: old,
        offset: prev.offset,
        depth: stop,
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
        state.batches(&mut pass, items, viewport, off.offset, Some(bindings));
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
        state.batches(&mut pass, items, viewport, off.offset, Some(bindings));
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
        p.finish(e, shadow_pairs, extra);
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
                render: default(),
                masks: default(),
                indexed: default(),
                counted: true,
                cuts: default(),
                #[cfg(feature = "cut-study")]
                hierarchy: default(),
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
    /// the coarse grid, candidate hits, one reserved word and cut decisions.
    pub fn readback(&self) -> &w::Buffer {
        &self.read
    }
}
