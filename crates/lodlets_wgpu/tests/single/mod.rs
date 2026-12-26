//! Single-representation scenes exercise the same Renderer as mixed models.
//! Keep the reference draws and the comparison shaders separate from our production passes.
use super::{
    Camera, Canvas, DrawModel, Formats, FrameSettings, HandoffMode, Look, Object, ObjectId,
    Pipelines, Program, Programs, Scene, VoxelProgram, handoff::Handoff,
};
use crate::meshlets::meshes::Meshes;
use crate::voxels::{draw::ModelVoxels, streamer::StreamedVoxels};
use anyhow::Result;
use glam::{Mat4, UVec2};
use lodlets::{ModelConfig, Part, Use, ViewQuality};
use std::sync::Arc;
use wesl::{Compiler, resolver::StandardResolver};
use wgpu as w;

mod bush;
#[path = "../native/file.rs"]
mod file;
mod knot;
#[path = "../native/mod.rs"]
mod native;
mod shadows;
mod streaming;
mod triangles;
mod volume;

const SHADERS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/single");
const COLOR: w::TextureFormat = w::TextureFormat::Rgba8UnormSrgb;
const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;

fn compile(folder: &str, module: &str) -> Result<Program> {
    let mut resolver = StandardResolver::new(folder);
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    Ok(Program {
        source: compiler
            .compile_module(&module.parse()?)?
            .to_string()
            .into(),
        vertex: "vertex",
        solid: "solid",
        tested: "tested",
        shadow: None,
        always_fades: false,
        resources: None,
    })
}

fn program() -> Result<Program> {
    compile(SHADERS, "package::triangles")
}

fn pipelines(device: &w::Device, meshlets: Program) -> Result<Pipelines> {
    let formats = Formats {
        colors: vec![COLOR],
        depth: DEPTH,
        words: [0; 2],
    };
    let voxels = VoxelProgram {
        source: compile(SHADERS, "package::volume")?.source,
        vertex: "vertex",
        early_depth: None,
        clipped: "clipped",
        camera: "camera",
        shadow: "shadow",
        resources: None,
    };
    let mut far = meshlets.clone();
    far.always_fades = true;
    Ok(Pipelines::new(
        device,
        formats,
        Programs {
            placements: None,
            meshlets,
            voxels,
            far,
        },
    ))
}

// Build a one-part fixture directly so tests can supply custom buffers and simulate eviction.
fn look(meshes: Arc<Meshes>, coarse: Arc<ModelVoxels>, kind: Use) -> Look {
    let mut policy = ModelConfig::default().policy(None);
    policy.lod = kind.into();
    let part = Part {
        policy,
        tag: None,
        placements: vec![],
        set: None,
        merges: 0,
    };
    let handoff = Handoff::new(&[part], coarse.as_ref());
    let model = DrawModel {
        id: coarse.id(),
        meshes,
        voxels: Arc::new(StreamedVoxels::from(coarse.clone())),
        coarse,
        handoff,
        materials: vec![],
        textures: vec![],
    };
    Look {
        model: Arc::new(model),
        materials: vec![],
        version: 0,
    }
}

fn copies(places: &[Mat4]) -> Vec<Object> {
    places
        .iter()
        .zip(0..)
        .map(|(&world, id)| Object {
            id: ObjectId(id),
            look: Some(0),
            world,
            mode: HandoffMode::Auto,
            seed: id as u32,
            shadows: false,
            error_scale: 1.,
            voxel_scale: 1.,
            reach: 0.,
            strength: 1.,
            custom: [0; 2],
        })
        .collect()
}
fn scene(objects: &[Object]) -> Scene {
    let mut scene = Scene::default();
    for object in objects {
        scene.insert(*object);
    }
    scene.advance();
    scene
}

struct Settings {
    error: f32,
    skip_hidden: bool,
    passes: usize,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            error: 1.,
            skip_hidden: false,
            passes: 4,
        }
    }
}
impl Settings {
    fn frame(&self) -> FrameSettings {
        FrameSettings {
            quality: ViewQuality {
                triangle_error: self.error,
                voxel_size: 1.,
                shadow_voxel_size: 1.,
                ..ViewQuality::HIGH
            }
            .checked(),
            sharpness: 0.,
            skip_hidden: self.skip_hidden,
            paint: false,
            store_shadows: false,
            crowds: false,
            voxel_passes: self.passes,
            list_bytes: 64 << 20,
        }
    }
}
/// What the renderer draws to.
pub struct Screen {
    pub size: UVec2,
    pub color: w::Texture,
    pub depth: w::Texture,
    /// Shaders read this copy, because they can't read the depth that they draw to.
    depth_copy: w::Texture,
}

impl Screen {
    fn new(device: &w::Device, size: UVec2) -> Self {
        let texture = |format, usage| {
            device.create_texture(&w::TextureDescriptor {
                label: None,
                size: extent(size),
                mip_level_count: 1,
                sample_count: 1,
                dimension: w::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let drawn = w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC;
        let read = w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST;
        Self {
            size,
            color: texture(COLOR, drawn),
            depth: texture(DEPTH, drawn),
            depth_copy: texture(DEPTH, read),
        }
    }

    pub fn clear(&self, encoder: &mut w::CommandEncoder) {
        let sky = w::Color {
            r: 0.3,
            g: 0.5,
            b: 0.8,
            a: 1.,
        };
        // Depth is reversed, so 0 is the farthest.
        drop(self.pass(encoder, w::LoadOp::Clear(sky), w::LoadOp::Clear(0.)));
    }

    pub fn pass<'e>(
        &self,
        encoder: &'e mut w::CommandEncoder,
        color: w::LoadOp<w::Color>,
        depth: w::LoadOp<f32>,
    ) -> w::RenderPass<'e> {
        encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &self.color.create_view(&Default::default()),
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: color,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &self.depth.create_view(&Default::default()),
                depth_ops: Some(w::Operations {
                    load: depth,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        })
    }
}

impl Canvas for Screen {
    fn begin<'e>(&self, encoder: &'e mut w::CommandEncoder, _view: usize) -> w::RenderPass<'e> {
        // There is only the camera. A new pass covers the whole screen, as the camera does.
        self.pass(encoder, w::LoadOp::Load, w::LoadOp::Load)
    }

    fn copy_depth(&self, encoder: &mut w::CommandEncoder) {
        encoder.copy_texture_to_texture(
            self.depth.as_image_copy(),
            self.depth_copy.as_image_copy(),
            extent(self.size),
        );
    }
}

pub fn extent(size: UVec2) -> w::Extent3d {
    w::Extent3d {
        width: size.x,
        height: size.y,
        depth_or_array_layers: 1,
    }
}
