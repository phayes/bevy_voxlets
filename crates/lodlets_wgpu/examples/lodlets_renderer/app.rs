//! A small renderer with shadows that draws a forest as meshlets, voxels and far meshes.
use super::screen::{CLEAR, COLORS, DEPTH, Screen, color, depth};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{
    DVec3, Mat4, UVec2, Vec3, Vec4, camera::rh::proj::directx::orthographic,
    dcamera::rh::view::look_at_mat4,
};
use lodlets::{ModelLayout, ViewQuality};
use lodlets_wgpu::draw::{
    Bindings, Camera, Counts, DrawModel, FarGroup, FarTotals, Formats, FrameSettings, FrameView,
    GroupId, HandoffMode, Kind, Loader, Look, Material, Member, Object, ObjectId, PreviousUniform,
    Program, Programs, Renderer, Resources, Shader, ShadowProgram, Source, StreamStats, Streaming,
    Targets, Totals, Update, ViewId, ViewUniform, VoxelProgram,
};
use std::sync::Arc;
use wesl::{Compiler, resolver::StandardResolver};
use wgpu::{self as w, util::DeviceExt};

/// Bytes from one [`ViewUniform`] to the next.
const VIEW: u32 = 512;
const _: () = assert!(size_of::<ViewUniform>() == VIEW as usize);
const SHADERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/lodlets_renderer");
/// How much light shines through leaves, and how much lighter their veins are. Must match
/// `Leaf` in `thin.wesl`.
pub const LEAF: [f32; 2] = [0.6, 0.35];
/// The furthest that the function in `wind.wesl` moves anything, in world units.
pub const SWAY: f32 = 0.4;

/// What `light.wgsl` reads.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Light {
    clip_from_world: Mat4,
    world_from_clip: Mat4,
    shadow_from_world: Mat4,
    sun: Vec4,
    eye: Vec4,
}

/// What a frame draws.
pub struct Scene<'a> {
    pub camera: Camera,
    /// Unit vector towards the sun.
    pub sun: Vec3,
    /// Half the width and height of the area around [`Self::shadow_center`], in world units.
    pub shadow_reach: f32,
    pub shadow_center: DVec3,
    pub trees: &'a [Mat4],
    /// The furthest that wind may move any part of a tree. Use [`SWAY`], or zero for no wind.
    pub sway: f32,
    /// How strong the wind is, from 0 to 1.
    pub wind: f32,
    /// The time in seconds, for the wind.
    pub time: f32,
    pub mode: HandoffMode,
    pub settings: FrameSettings,
    /// Cell width of the far meshes, or `None` to always draw single trees.
    pub far: Option<f32>,
}

pub struct App {
    device: w::Device,
    queue: w::Queue,
    pub screen: Screen,
    pub loader: Loader,
    pub renderer: Renderer,
    /// The trees, kept from frame to frame.
    pub objects: lodlets_wgpu::draw::Scene,
    /// Limits for loading voxels, and what was going on before the last frame.
    pub streaming: Streaming,
    pub streamed: StreamStats,
    /// How much memory far meshes may use, in bytes.
    pub far_bytes: u64,
    /// What the last frame drew.
    pub counts: Counts,
    /// True if the last frame reused shadows from an earlier frame.
    pub stored: bool,
    /// Another camera to prepare in every frame, and whether it comes first. Its image is never
    /// drawn, so this only tests that cameras don't disturb each other.
    pub other: Option<(Camera, bool)>,
    model: Arc<DrawModel>,
    /// The leaf shader, and for each of the model's meshes whether it's a leaf.
    leaf: Arc<Shader>,
    leaves: Vec<bool>,
    /// The camera and then the shadow map, and the camera in the last frame.
    views: w::Buffer,
    previous: w::Buffer,
    /// The time now and in the last frame.
    wind: w::Buffer,
    /// The camera and the time in the last frame.
    last: Option<(Camera, f32)>,
    own: Own,
}

/// This app's shaders, from [`programs`].
pub struct Shaders {
    pub programs: Programs,
    /// Draws leaves.
    pub leaf: Program,
    /// What `wind.wesl` reads.
    pub wind: w::Buffer,
}

/// This app's own pipelines and bindings.
struct Own {
    ground: w::RenderPipeline,
    join: w::RenderPipeline,
    shine: w::RenderPipeline,
    light: w::Buffer,
    /// The light, for `ground` and for `shine`.
    lights: [w::BindGroup; 2],
    images: w::BindGroup,
}

type StageCallback<'a> =
    &'a mut (dyn FnMut(lodlets_wgpu::draw::Stage, &Screen, &mut w::CommandEncoder) + 'a);

impl App {
    /// Draws copies of one model. Its leaves are the materials with the tag `Leaf`. Pass the
    /// shaders from [`programs`].
    pub fn new(
        (device, queue): (&w::Device, &w::Queue),
        shaders: Shaders,
        source: &Source,
        size: UVec2,
    ) -> Result<Self> {
        let formats = Formats {
            colors: COLORS.to_vec(),
            depth: DEPTH,
            words: [0; 2],
        };
        let leaf = Shader::new(device, shaders.leaf);
        let loader = Loader::new(formats, shaders.programs, None);

        // An app would load models on another thread, and keep drawing in the meantime.
        let mut loading = loader.start(source, (device, queue))?;
        let model = loop {
            if let Some(model) = loading.advance()? {
                break model;
            }
            device.poll(w::PollType::wait_indefinitely())?;
        };

        // Compile every pipeline now. Otherwise the first frame that needs one waits for it.
        let own = &loader.pipelines().context("no model is loaded")?.meshlets;
        for kind in Kind::all() {
            own.warm(device, &own.matte, kind);
            own.warm(device, &leaf, kind);
        }

        let layout: &ModelLayout = source.layout();
        let leaves = model.materials.iter().map(|&material| {
            let tag = &layout.scene.materials[material].tag;
            tag.as_deref() == Some("Leaf")
        });

        let screen = Screen::new(device, size);
        let uniform = |size| {
            device.create_buffer(&w::BufferDescriptor {
                label: None,
                size,
                usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            leaves: leaves.collect(),
            leaf: leaf.into(),
            own: Own::new(device, &screen),
            screen,
            loader,
            renderer: Renderer::default(),
            objects: Default::default(),
            streaming: Streaming::default(),
            streamed: StreamStats::default(),
            far_bytes: 512 << 20,
            counts: Counts::default(),
            stored: false,
            other: None,
            model,
            views: uniform(2 * u64::from(VIEW)),
            previous: uniform(size_of::<PreviousUniform>() as u64),
            wind: shaders.wind,
            last: None,
            device: device.clone(),
            queue: queue.clone(),
        })
    }

    /// Draws one frame. Returns how much was drawn and how many far meshes are ready. It takes
    /// several frames to make one.
    ///
    /// While far meshes are being made, the first number can be missing or arrive a frame late.
    pub fn draw(&mut self, scene: &Scene) -> Result<(Option<Totals>, FarTotals)> {
        self.draw_with(scene, None)
    }

    /// Insert application work after meshlets, before the voxel depth snapshot.
    pub fn draw_with(
        &mut self,
        scene: &Scene,
        mut after: Option<StageCallback<'_>>,
    ) -> Result<(Option<Totals>, FarTotals)> {
        let (device, queue) = (&self.device, &self.queue);
        // Load the voxels that earlier frames wanted. Until they arrive, coarser ones are drawn.
        let wants = &mut self.renderer.wants;
        self.streamed = self.loader.update(device, wants, &self.streaming);
        let pipelines = self.loader.pipelines().context("no model is loaded")?;
        let camera = &scene.camera;
        let area = (scene.shadow_center, scene.shadow_reach);
        let shadow = shadow_camera(scene.sun, area, self.screen.shadow_size());

        // Describe the camera and the shadow map to the shaders.
        let own = (*camera, scene.time);
        let (last, last_time) = self.last.replace(own).unwrap_or(own);
        let wind = [scene.time, last_time];
        queue.write_buffer(&self.wind, 0, bytemuck::cast_slice(&wind));
        let views = [ViewUniform::new(camera), ViewUniform::new(&shadow)];
        queue.write_buffer(&self.views, 0, bytemuck::cast_slice(&views));
        let previous = PreviousUniform::new(&last);
        queue.write_buffer(&self.previous, 0, bytemuck::bytes_of(&previous));
        let light = Light {
            clip_from_world: camera.clip_from_world,
            world_from_clip: camera.clip_from_world.inverse(),
            shadow_from_world: shadow.clip_from_world,
            sun: scene.sun.extend(0.),
            eye: camera.view_from_world.inverse().w_axis.as_vec4(),
        };
        queue.write_buffer(&self.own.light, 0, bytemuck::bytes_of(&light));

        // Trees that stay the same cost nothing. An app would only pass on what changes.
        let objects = scene.trees.iter().zip(0..).map(|(&world, id)| Object {
            id: ObjectId(id),
            look: Some(0),
            world,
            mode: scene.mode,
            seed: lodlets_wgpu::draw::seed(id),
            shadows: true,
            error_scale: 1.,
            voxel_scale: 1.,
            reach: scene.sway,
            strength: scene.wind,
            // A shader could write this ID to a texture to identify the tree under the cursor.
            custom: [id as u32, 0],
        });
        let objects: Vec<_> = objects.collect();
        for &object in &objects {
            self.objects.insert(object);
        }
        // IDs count up from zero, so the last ones belong to trees that are gone.
        for id in objects.len()..self.objects.len() {
            self.objects.remove(ObjectId(id as u64));
        }
        self.objects.advance();

        // Trees that are close together share a far mesh.
        let members = objects.iter().map(|object| {
            let own = Member {
                key: (object.id, self.model.id),
                world: object.world,
                seed: object.seed,
                mode: object.mode,
            };
            (tile(object.world), own, &self.model)
        });
        let members: Vec<_> = members.filter(|_| scene.far.is_some()).collect();
        let settings = members.iter().zip(scene.far.iter().cycle());
        let far = self.renderer.groups.update(
            (device, queue),
            pipelines,
            Update {
                settings: settings
                    .map(|((group, ..), &pitch)| (*group, FarGroup::new(pitch)))
                    .collect(),
                pitch_scale: 1.,
                members,
                loading: Default::default(),
                most_bytes: self.far_bytes,
            },
        );

        // Use the leaf shader for leaves, and the plain one for everything else.
        let plain = &pipelines.meshlets.matte;
        let look = || {
            let materials = self.leaves.iter().map(|&leaf| {
                let shader = if leaf { &self.leaf } else { plain };
                Material::Shader(shader.clone())
            });
            Look {
                model: self.model.clone(),
                materials: materials.collect(),
                version: 0,
            }
        };
        let depth_view = self.screen.depth_copy.create_view(&Default::default());
        let mut prepare = |number: u64, camera: Camera| {
            self.renderer.prepare(
                (device, queue),
                pipelines,
                &[
                    FrameView::new(ViewId([number, 0, 0]), camera),
                    FrameView::new(ViewId([number, 1, 0]), shadow),
                ],
                &scene.settings,
                (vec![Some(look())], &self.objects),
                Targets {
                    view: &self.views,
                    previous: &self.previous,
                    depth: &depth_view,
                },
            )
        };
        if let Some((other, true)) = self.other {
            prepare(1, other)?;
        }
        let mut frame = prepare(0, *camera)?;
        if let Some((other, false)) = self.other {
            prepare(1, other)?;
        }
        self.counts = frame.counts();
        self.stored = frame.layers().any(|(_, layer)| layer.ready);

        // Draw the app's own things first. Copy their depth, so that voxel rays stop there.
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = self.screen.clear(&mut encoder);
            pass.set_pipeline(&self.own.ground);
            pass.set_bind_group(0, &self.own.lights[0], &[]);
            pass.draw(0..4, 0..1);
        }
        lodlets_wgpu::draw::Canvas::copy_depth(&self.screen, &mut encoder);
        let bindings = Bindings {
            offsets: [0, 0],
            lights: &[VIEW],
            materials: None,
        };
        if let Some(after) = after.as_mut() {
            self.renderer.record_staged(
                (device, pipelines),
                &mut encoder,
                &mut frame,
                (bindings, true),
                &self.screen,
                |stage, e| after(stage, &self.screen, e),
            );
        } else {
            self.renderer.record(
                (device, pipelines),
                &mut encoder,
                &mut frame,
                (bindings, true),
                &self.screen,
            );
        }

        // Combine stored model shadows with the shadows drawn this frame.
        for (_, layer) in frame.layers() {
            let shift = device.create_buffer_init(&w::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&layer.shift),
                usage: w::BufferUsages::UNIFORM,
            });
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &self.own.join.get_bind_group_layout(0),
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: w::BindingResource::TextureView(&layer.depth),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: shift.as_entire_binding(),
                    },
                ],
            });
            let mut pass = lodlets_wgpu::draw::Canvas::begin(&self.screen, &mut encoder, 1);
            pass.set_pipeline(&self.own.join);
            pass.set_bind_group(0, &group, &[]);
            let [x, y, width, height] = layer.scissor;
            pass.set_scissor_rect(x, y, width, height);
            pass.draw(0..3, 0..1);
        }

        // Light the result.
        {
            let image = self.screen.image.create_view(&Default::default());
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                color_attachments: &[Some(color(&image, CLEAR))],
                ..Default::default()
            });
            pass.set_pipeline(&self.own.shine);
            pass.set_bind_group(0, &self.own.lights[1], &[]);
            pass.set_bind_group(1, &self.own.images, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);

        // Waiting for every frame is slow. An app would use what earlier frames report.
        device.poll(w::PollType::wait_indefinitely())?;
        Ok((self.renderer.collect(|_| true).pop(), far))
    }
}

/// Numbers the square of ground that an object stands on, 32 units wide.
fn tile(world: Mat4) -> GroupId {
    let at = (world.w_axis / 32.).floor().as_ivec4().as_uvec4();
    GroupId(u64::from(at.x) << 32 | u64::from(at.z))
}

/// Compiles this app's shaders together with the modules that they import.
pub fn programs(device: &w::Device) -> Result<Shaders> {
    let mut resolver = StandardResolver::new(SHADERS);
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    let early_depth = if device
        .features()
        .contains(w::Features::SHADER_EARLY_DEPTH_TEST)
    {
        compiler.options.features.set("early_depth", true);
        Some(
            compiler
                .compile_module(&"package::voxels".parse()?)?
                .to_string()
                .into(),
        )
    } else {
        None
    };
    compiler.options.features.set("early_depth", false);
    let compile = |name: &str| -> Result<String> {
        let source = compiler.compile_module(&format!("package::{name}").parse()?)?;
        Ok(source.to_string())
    };

    // The app's own settings for leaves and for the wind, in bind group 3.
    let uniform = |binding, visibility| w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Buffer {
            ty: w::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            uniform(0, w::ShaderStages::FRAGMENT),
            uniform(1, w::ShaderStages::VERTEX),
        ],
    });
    // Uniform buffers need whole blocks of 16 bytes on some devices.
    let [leaf, wind] = [LEAF, [0.; 2]].map(|own| {
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[own, [0.; 2]]),
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        })
    });
    let entries = [(0, &leaf), (1, &wind)].map(|(binding, buffer)| w::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    });
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &entries,
    });
    let resources = Some(Resources { layout, group });

    let meshlets = Program {
        source: compile("meshlets")?.into(),
        vertex: "vertex",
        solid: "solid",
        tested: "tested",
        shadow: Some(ShadowProgram {
            vertex: "shadow",
            holes: "shadow_tested",
            clamped_vertex: "shadow_clamped",
            clamped_depth: "shadow_depth",
        }),
        always_fades: false,
        resources: resources.clone(),
    };
    let leaf = Program {
        vertex: "vertex",
        solid: "leaf_solid",
        tested: "leaf_tested",
        ..meshlets.clone()
    };
    let programs = Programs {
        placements: None,
        meshlets,
        far: Program {
            source: compile("far")?.into(),
            vertex: "vertex",
            solid: "camera",
            tested: "camera",
            shadow: None,
            always_fades: true,
            resources: resources.clone(),
        },
        voxels: VoxelProgram {
            source: compile("voxels")?.into(),
            vertex: "vertex",
            early_depth,
            clipped: "clipped",
            camera: "camera",
            shadow: "shadow",
            resources,
        },
    };
    Ok(Shaders {
        programs,
        leaf,
        wind,
    })
}

/// Creates a sunlight shadow map centered on `center`, covering a square of side `2 * reach`.
pub fn shadow_camera(sun: Vec3, (center, reach): (DVec3, f32), size: UVec2) -> Camera {
    let eye = center + 60. * sun.as_dvec3();
    let view = look_at_mat4(eye, center, DVec3::Y);
    // Swap the near and far distances to reverse the depth.
    let lens = orthographic(-reach, reach, -reach, reach, 120., 0.);
    Camera::shadow(view, lens, size)
}

impl Own {
    fn new(device: &w::Device, screen: &Screen) -> Self {
        let shader = device.create_shader_module(w::include_wgsl!("light.wgsl"));
        let light = device.create_buffer(&w::BufferDescriptor {
            label: None,
            size: size_of::<Light>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pipeline = |vertex, fragment, targets: &[_], depth: Option<_>| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: None,
                vertex: w::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets,
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: depth,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let colors = COLORS.map(|format| Some(format.into()));
        let ground = pipeline("ground_corner", "ground", &colors, Some(depth()));
        let join = pipeline("whole_image", "join", &[], Some(depth()));
        let image = [Some(screen.image.format().into())];
        let shine = pipeline("whole_image", "shine", &image, None);

        let bind = |layout, resources: Vec<w::BindingResource>| {
            let entries = (0..).zip(resources);
            let entries =
                entries.map(|(binding, resource)| w::BindGroupEntry { binding, resource });
            device.create_bind_group(&w::BindGroupDescriptor {
                label: None,
                layout: &layout,
                entries: &entries.collect::<Vec<_>>(),
            })
        };
        let [color, normal, _] = &screen.colors;
        let views = [color, normal, &screen.depth, &screen.shadow];
        let views = views.map(|texture| texture.create_view(&Default::default()));
        let views = views.iter().map(w::BindingResource::TextureView).collect();
        // Each pipeline made its own layout, so they can't share a bind group.
        let lights = [&ground, &shine].map(|pipeline| {
            let layout = pipeline.get_bind_group_layout(0);
            bind(layout, vec![light.as_entire_binding()])
        });
        Self {
            lights,
            images: bind(shine.get_bind_group_layout(1), views),
            ground,
            join,
            shine,
            light,
        }
    }
}

/// Skips hidden meshlets, and draws shadows again in every frame.
pub fn settings(quality: ViewQuality) -> FrameSettings {
    FrameSettings {
        quality: quality.checked(),
        sharpness: 0.,
        skip_hidden: true,
        paint: false,
        store_shadows: false,
        crowds: true,
        voxel_passes: 4,
        list_bytes: 64 << 20,
    }
}
