//! Turns a baked model into something to draw.
use super::{
    draw::{self, Program, Shader, ShadowProgram},
    gpu::Formats,
    handoff::{self, FarPart, Handoff},
    meshes::{MeshBuffers, MeshSource, Meshes, PartSource, Surface},
    voxels::{self, ModelVoxels, Reserved, VoxelSource},
};
use anyhow::{Context, Result};
use lodlets_core::rules::VoxletHandoffMode;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use voxlets::bake::Wrap;
use voxlets_model::GpuModel;
use wgpu as w;

/// Draws meshlets that have no material as a plain matte surface.
const MATTE: Program = Program {
    source: voxlets_shaders::MESHLETS,
    camera: ["camera_corner", "camera", "camera_holes"],
    shadow: Some(ShadowProgram {
        vertex: "shadow_corner",
        holes: "shadow_holes",
        clamped: ["shadow_corner_clamped", "shadow_depth"],
    }),
    always_fades: false,
};
/// Draws far meshes, whose pixels are only partly covered.
const FAR: Program = Program {
    source: voxlets_shaders::FAR,
    camera: ["far_corner", "far", "far"],
    shadow: None,
    always_fades: true,
};
/// Draws voxels.
const VOXELS: voxels::Program = voxels::Program {
    source: voxlets_shaders::MODEL,
    vertex: "model_bounds",
    camera: ["clipped", "camera"],
    shadow: "model_shadow",
};

/// Everything compiled for drawing models.
pub(super) struct Pipelines {
    pub meshlets: draw::Pipelines,
    pub far: Arc<Shader>,
    pub voxels: voxels::Pipelines,
    /// Splits samples between the two, from [`handoff::pipeline`].
    pub share: w::ComputePipeline,
}

impl Pipelines {
    pub fn new(device: &w::Device, formats: Formats) -> Self {
        let voxels = voxels::Pipelines::new(device, &formats, VOXELS);
        Self {
            share: handoff::pipeline(device, &voxels),
            voxels,
            meshlets: draw::Pipelines::new(device, formats, MATTE),
            far: Shader::new(device, FAR).into(),
        }
    }
}

/// A model that is ready to draw.
pub(super) struct DrawModel {
    /// Unique model ID that survives changes to the frame's model list.
    pub id: u64,
    pub meshes: Arc<Meshes>,
    pub voxels: Arc<ModelVoxels>,
    pub handoff: Handoff,
    /// Index of each mesh's material in the model.
    pub materials: Vec<usize>,
    /// In the order of the model's images. Images that only voxels use are missing.
    pub textures: Vec<Option<w::TextureView>>,
    /// Holds the voxel memory reservation until the model is dropped.
    _memory: Reserved,
}

impl DrawModel {
    /// Pass the model's voxel memory reservation. Returns an error if placement or
    /// meshlet lists exceed device limits, a mesh is empty or a required texture is missing.
    pub fn new(
        device: &w::Device,
        pipelines: &Pipelines,
        model: &GpuModel,
        memory: Reserved,
    ) -> Result<Self> {
        let layout = &model.layout;
        let voxels = layout.parts.iter().zip(&model.voxels);
        let voxels = voxels.map(|(part, voxels)| VoxelSource {
            voxels: voxels.as_ref(),
            switch: part.policy.switch,
            grouped: part.policy.far,
        });
        let voxels = ModelVoxels::new(device, &pipelines.voxels, voxels);
        let handoff = Handoff::new(&layout.parts, &voxels);

        // Parts that switch to voxels must not fade out because of their size too.
        let parts = layout.parts.iter().zip(&layout.part_meshes).enumerate();
        let parts = parts.map(|(p, (part, meshes))| {
            let transform = |&i: &usize| layout.scene.placements[i].transform;
            let transforms = part.placements.iter().map(transform);
            let joins = handoff.fades(p);
            PartSource {
                placements: meshes.iter().copied().zip(transforms).collect(),
                fade_out: if joins { 0. } else { part.policy.fade_out },
                joins,
            }
        });
        let parts = parts.collect();
        let sources = (0..layout.meshes.len()).map(|mesh| source(device, model, mesh));
        let (sources, materials): (Vec<_>, _) =
            sources.collect::<Result<Vec<_>>>()?.into_iter().unzip();
        let meshes = Meshes::new(device, &pipelines.meshlets, &sources, parts)?;

        // Number each model even when several load at the same time.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Ok(Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            meshes: meshes.into(),
            voxels: voxels.into(),
            handoff,
            materials,
            textures: model.textures.clone(),
            _memory: memory,
        })
    }

    /// List parts a far mesh can replace in this mode, with their switch thresholds.
    pub fn far_parts(&self, mode: VoxletHandoffMode) -> impl Iterator<Item = FarPart<'_>> {
        self.handoff.far_parts(&self.voxels, mode)
    }
}

/// Describes one mesh of a model. Also returns the index of its material.
fn source<'a>(
    device: &w::Device,
    model: &'a GpuModel,
    mesh: usize,
) -> Result<(MeshSource<'a>, usize)> {
    let layout = &model.layout;
    let lod = layout.meshes[mesh].lod;
    let surface = &layout.scene.surfaces[layout.lods[lod].surface];
    let material = &layout.scene.materials[surface.material];
    let (tables, lod) = (&model.tables[mesh], &model.lods[lod]);
    let hierarchy = &lod.meshlets.hierarchy;
    let triangles = hierarchy.meshlets.iter().map(|m| m.triangle_count).max();
    let texture = |id: Option<usize>| {
        let view = id.map(|id| model.textures[id].as_ref().context("a texture is missing"));
        view.transpose()
    };
    let source = MeshSource {
        buffers: MeshBuffers {
            groups: &tables.groups,
            order: &tables.order,
            meshlets: &lod.meshlets.meshlets,
            bounds: &lod.meshlets.bounds,
            lists: &lod.meshlets.vertices,
            triangles: &lod.meshlets.triangles,
            vertices: &lod.vertices,
        },
        limits: tables.limits.clone(),
        bounds: surface.bounds,
        counts: [hierarchy.meshlets.len(), hierarchy.groups.len()],
        triangles: triangles.context("a mesh has no meshlets")?,
        surface: Surface {
            color: material.color,
            cutoff: material.cutoff,
            normal_scale: material.normal_scale,
            double_sided: material.double_sided,
            color_map: texture(material.color_texture)?,
            normal_map: texture(material.normal_texture)?,
            sampler: sampler(device, (material.wrap, material.smooth)),
        },
    };
    Ok((source, surface.material))
}

/// Pass a material's horizontal and vertical wrap modes and whether to smooth enlarged pixels.
pub(super) fn sampler(device: &w::Device, (wrap, smooth): ([Wrap; 2], bool)) -> w::Sampler {
    let [across, down] = wrap.map(|wrap| match wrap {
        Wrap::Repeat => w::AddressMode::Repeat,
        Wrap::Mirror => w::AddressMode::MirrorRepeat,
        Wrap::Clamp => w::AddressMode::ClampToEdge,
    });
    device.create_sampler(&w::SamplerDescriptor {
        label: Some("Voxlets mesh"),
        address_mode_u: across,
        address_mode_v: down,
        mag_filter: if smooth {
            w::FilterMode::Linear
        } else {
            w::FilterMode::Nearest
        },
        min_filter: w::FilterMode::Linear,
        mipmap_filter: w::MipmapFilterMode::Linear,
        ..Default::default()
    })
}
