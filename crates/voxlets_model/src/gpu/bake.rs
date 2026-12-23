//! Hands parts of a model to the voxel baker without leaving the GPU.
use super::*;
use crate::{ModelConfig, Part};
use glam::{UVec2, Vec4};
use voxlets_bake::{GpuBaker, GpuInput, GpuMaterial, GpuMesh, GpuScene, Texel};

const HAS_COLOR: u32 = 1;
const HAS_NORMAL: u32 = 2;
const SMOOTH: u32 = 4;
/// Pixels on each side of the square that one workgroup converts.
const TILE: u32 = 8;

/// Matches `Params` in `texels.wesl`.
#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Params {
    color: Vec4,
    size: UVec2,
    base: u32,
    flags: u32,
    levels: UVec2,
    wrap: UVec2,
    normal_scale: f32,
    pad: [u32; 3],
}

/// A material and the maps to read for it, before its texels have been written.
struct Conversion {
    params: Params,
    maps: [w::TextureView; 2],
    material: GpuMaterial,
}

/// Returns the largest copy of a texture that fits, as its level and size. `features` are
/// the device's.
fn fitting(view: &w::TextureView, limit: u32, features: w::Features) -> Result<(u32, UVec2)> {
    let texture = view.texture();
    let sample = w::TextureSampleType::Float { filterable: true };
    ensure!(
        texture.dimension() == w::TextureDimension::D2
            && texture.depth_or_array_layers() == 1
            && texture.sample_count() == 1
            && texture.usage().contains(w::TextureUsages::TEXTURE_BINDING)
            && texture.format().sample_type(None, Some(features)) == Some(sample),
        "a texture isn't a single-sampled 2D float texture with TEXTURE_BINDING usage"
    );
    let full = UVec2::new(texture.width(), texture.height());
    let copies =
        (0..texture.mip_level_count()).map(|level| (level, (full >> level).max(UVec2::ONE)));
    let mut fitting = copies.filter(|(_, size)| size.max_element() <= limit);
    fitting.next().with_context(|| {
        format!(
            "a {}×{} texture has no smaller copy within the {limit} pixel limit. \
             Add smaller copies or raise voxlets.max_texture",
            full.x, full.y
        )
    })
}

impl Importer {
    /// Prepares one part of a model for baking into voxels. Use a baker that shares this
    /// importer's device. The result doesn't depend on `source` afterwards.
    ///
    /// Textures that are too large use one of their smaller copies. Those usually store 8
    /// bits per channel, so rounding can move the edge of a cut-out slightly.
    ///
    /// Returns an error if a texture has no copy small enough for the settings, or if
    /// the part needs a larger buffer than the device allows.
    pub fn scene(
        &self,
        baker: &GpuBaker,
        source: &GpuSource,
        part: &Part,
        config: &ModelConfig,
    ) -> Result<GpuScene> {
        let shared = &self.0;
        let contents = part.contents(&source.scene);

        // Find a place for each material's texels.
        let mut conversions = vec![];
        let mut total = 0;
        for &id in &contents.materials {
            let material = &source.scene.materials[id];
            let conversion = shared.conversion(
                material,
                &source.textures,
                config.voxlets.max_texture,
                total,
            )?;
            let UVec2 { x, y } = conversion.params.size;
            let count = x.checked_mul(y).and_then(|n| n.checked_add(total));
            total = count.context("the part's textures are too large")?;
            conversions.push(conversion);
        }
        let texels = shared
            .output(u64::from(total) * size_of::<Texel>() as u64)
            .context("the part's textures are too large. Lower voxlets.max_texture")?;

        let mut encoder = shared.device.create_command_encoder(&Default::default());
        for conversion in &conversions {
            shared.convert(&mut encoder, conversion, &texels);
        }
        shared.submit(encoder)?;

        let meshes: Vec<_> = contents
            .surfaces
            .iter()
            .map(|&(id, material)| {
                let GpuSurface {
                    vertices,
                    vertex_count,
                    indices,
                } = source.surfaces[id].clone();
                GpuMesh {
                    vertices,
                    vertex_count,
                    indices,
                    triangles: source.scene.surfaces[id].triangles,
                    material,
                    bounds: source.scene.surfaces[id].bounds,
                }
            })
            .collect();
        let materials: Vec<_> = conversions.iter().map(|c| c.material).collect();
        baker.scene(&GpuInput {
            meshes: &meshes,
            materials: &materials,
            texels: &texels,
            placements: &contents.placements,
        })
    }
}

impl Shared {
    /// Works out how to convert a material, whose texels start at `base`.
    fn conversion(
        &self,
        material: &Material,
        textures: &[w::TextureView],
        limit: u32,
        base: u32,
    ) -> Result<Conversion> {
        material.check()?;
        let mut size = UVec2::ONE;
        let mut levels = [0; 2];
        let mut flags = if material.smooth { SMOOTH } else { 0 };
        let mut maps = [self.blank.clone(), self.blank.clone()];
        let used = [
            (material.color_texture, HAS_COLOR),
            (material.normal_texture, HAS_NORMAL),
        ];
        for (k, (texture, flag)) in used.into_iter().enumerate() {
            let Some(id) = texture else { continue };
            let view = textures.get(id).context("a material has no texture")?;
            let (level, own) = fitting(view, limit, self.device.features())?;
            // The baker keeps both maps in one picture, so it takes the larger size.
            size = size.max(own);
            levels[k] = level;
            flags |= flag;
            maps[k] = view.clone();
        }
        Ok(Conversion {
            params: Params {
                color: material.color,
                size,
                base,
                flags,
                levels: levels.into(),
                wrap: material.wrap.map(|w| w as u32).into(),
                normal_scale: material.normal_scale,
                pad: [0; 3],
            },
            maps,
            material: GpuMaterial {
                first_texel: base,
                width: size.x,
                height: size.y,
                cutoff: material.cutoff.unwrap_or(0.),
                bilinear: material.smooth,
                double_sided: material.double_sided,
                wrap: material.wrap,
            },
        })
    }

    /// Records writing a material's texels.
    fn convert(&self, encoder: &mut w::CommandEncoder, from: &Conversion, texels: &w::Buffer) {
        let params = self
            .device
            .create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("Voxlets material"),
                contents: bytemuck::bytes_of(&from.params),
                usage: U::UNIFORM,
            });
        let entries = [
            params.as_entire_binding(),
            w::BindingResource::TextureView(&from.maps[0]),
            w::BindingResource::TextureView(&from.maps[1]),
            texels.as_entire_binding(),
        ];
        let entries: Vec<_> = (0..)
            .zip(entries)
            .map(|(binding, resource)| w::BindGroupEntry { binding, resource })
            .collect();
        let group = self.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("Voxlets material"),
            layout: &self.pipelines.texels.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipelines.texels);
        pass.set_bind_group(0, &group, &[]);
        let UVec2 { x, y } = from.params.size;
        pass.dispatch_workgroups(x.div_ceil(TILE), y.div_ceil(TILE), 1);
    }
}
