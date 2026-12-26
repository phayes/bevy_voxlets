//! Turns a baked model into something to draw.
use super::{
    draw::{self, Program, Shader},
    gpu::Formats,
    handoff::Handoff,
    meshes::{MeshSource, Meshes, PartSource, PlacementSource, Surface},
    streamer::{StreamedVoxels, Streamer},
    voxels::{self, ModelVoxels, VoxelSource, Voxels},
};
use crate::{GpuModel, Wrap};
use anyhow::{Context, Result};
use lodlets::rules::HandoffMode;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use wgpu as w;

/// The shaders that give models their look.
#[derive(Clone)]
pub struct Programs {
    /// Only needed for applications using `Material::Pipelines`.
    pub placements: Option<draw::PlacementTable>,
    /// Draws meshlets that have no material.
    pub meshlets: Program,
    /// Draws far meshes. Their pixels are only partly covered, so set
    /// [`Program::always_fades`]. Far meshes never cast shadows.
    pub far: Program,
    pub voxels: voxels::Program,
}

/// Everything compiled for drawing models.
pub struct Pipelines {
    pub meshlets: draw::Pipelines,
    pub(super) far: Arc<Shader>,
    pub(super) voxels: voxels::Pipelines,
    /// Splits samples between meshlets and voxels.
    pub(super) share: w::ComputePipeline,
}

impl Pipelines {
    pub fn new(device: &w::Device, formats: Formats, programs: Programs) -> Self {
        let voxels = voxels::Pipelines::new(device, &formats, programs.voxels);
        Self {
            share: voxels.sharing(device, crate::SHARE, "decide"),
            voxels,
            meshlets: draw::Pipelines::new(device, formats, programs.meshlets, programs.placements),
            far: Shader::new(device, programs.far).into(),
        }
    }
}

/// A model that is ready to draw.
pub struct DrawModel {
    /// Unique model ID that survives changes to the frame's model list.
    pub id: u64,
    pub(super) meshes: Arc<Meshes>,
    /// The voxels that are loaded now.
    pub(super) voxels: Arc<StreamedVoxels>,
    /// The voxels before any others were loaded. These always stay in memory. Use them for
    /// whatever loading doesn't change, such as bounds.
    pub(super) coarse: Arc<ModelVoxels>,
    pub(super) handoff: Handoff,
    /// Index of each mesh's material in the model.
    pub materials: Vec<usize>,
    /// In the order of the model's images. Images that only voxels use are missing.
    pub textures: Vec<Option<w::TextureView>>,
}

impl DrawModel {
    /// Material specialization data in the same order as [`Self::materials`].
    pub fn meshes(&self) -> &[super::DrawMesh] {
        &self.meshes.list
    }

    /// Pass the voxels of each part, which don't have to be in `model`. Returns an error if
    /// placement or meshlet lists exceed device limits, a mesh is empty, a required texture is
    /// missing or the coarsest voxels can't be used.
    pub(super) fn new(
        (device, queue): (&w::Device, &w::Queue),
        pipelines: &Pipelines,
        streamer: &Streamer,
        (model, voxels): (&GpuModel, &[Option<Voxels>]),
    ) -> Result<Self> {
        let layout = &model.layout;
        // Use the outermost copy so the far mesh includes each placement only once.
        let mut merged = 0;
        let parts = layout.parts.iter().zip(voxels).enumerate();
        let sources = parts.map(|(p, (part, &voxels))| {
            let outermost = p >= merged;
            merged = merged.max(p + 1 + part.merges);
            VoxelSource {
                voxels,
                switch: part.policy.switch,
                grouped: part.policy.far && outermost,
                merges: part.merges,
                gradual: part.set.is_some(),
                solid: part.policy.solid,
            }
        });
        let voxels = streamer.add(device, &pipelines.voxels, sources)?;
        let coarse = voxels.current();
        let handoff = Handoff::new(&layout.parts, coarse.as_ref());

        // Parts that switch to voxels must not fade out because of their size too.
        let parts = layout.parts.iter().zip(&layout.part_meshes).enumerate();
        let parts = parts.map(|(p, (part, meshes))| {
            let placements = part.placements.iter().zip(meshes).map(|(&i, &mesh)| {
                let own = &layout.scene.placements[i];
                PlacementSource {
                    mesh,
                    transform: own.transform,
                    color: own.color,
                }
            });
            let taker = handoff.taker(p);
            PartSource {
                placements: placements.collect(),
                fade_out: match taker {
                    Some(_) => 0.,
                    None => part.policy.fade_out,
                },
                taker,
            }
        });
        let parts = parts.collect();
        let sources = (0..layout.meshes.len()).map(|mesh| source(device, model, mesh));
        let (sources, materials): (Vec<_>, _) =
            sources.collect::<Result<Vec<_>>>()?.into_iter().unzip();
        let meshes = Meshes::new((device, queue), &pipelines.meshlets, &sources, parts)?;

        // Number each model even when several load at the same time.
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Ok(Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            meshes: meshes.into(),
            voxels,
            coarse,
            handoff,
            materials,
            textures: model.textures.clone(),
        })
    }

    /// List parts a far mesh can replace in this mode, with their switch thresholds.
    pub(super) fn far_parts(&self, mode: HandoffMode) -> impl Iterator<Item = FarPart<'_>> {
        self.handoff
            .far_parts(self.coarse.as_ref(), mode)
            .filter_map(|part| {
                Some(FarPart {
                    number: part.number,
                    pixels_per_unit: part.pixels_per_unit,
                    coarsest: self.coarse.coarsest(part.number)?,
                })
            })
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
    let texture = |id: Option<usize>| {
        let view = id.map(|id| model.textures[id].as_ref().context("a texture is missing"));
        view.transpose()
    };
    let look = Surface {
        color: material.color,
        cutoff: material.cutoff,
        normal_scale: material.normal_scale,
        roughness: material.roughness,
        metallic: material.metallic,
        reflectance: material.reflectance,
        glow: material.emissive,
        double_sided: material.double_sided,
        color_map: texture(material.color_texture)?,
        normal_map: texture(material.normal_texture)?,
        sampler: sampler(device, (material.wrap, material.smooth)),
    };
    let mut source = MeshSource::new(&lod.meshlets, tables, &lod.vertices, look)?;
    source.first_color = lod.first_color;
    Ok((source, surface.material))
}

/// Pass a material's horizontal and vertical wrap modes and whether to smooth enlarged pixels.
pub fn sampler(device: &w::Device, (wrap, smooth): ([Wrap; 2], bool)) -> w::Sampler {
    let [across, down] = wrap.map(|wrap| match wrap {
        Wrap::Repeat => w::AddressMode::Repeat,
        Wrap::Mirror => w::AddressMode::MirrorRepeat,
        Wrap::Clamp => w::AddressMode::ClampToEdge,
    });
    device.create_sampler(&w::SamplerDescriptor {
        label: Some("LODlets mesh"),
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

pub(super) struct FarPart<'a> {
    pub number: usize,
    pub coarsest: &'a voxels::Coarsest,
    pub pixels_per_unit: f32,
}
