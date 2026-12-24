//! Whole trees and ground cover use the same WESL baker as the offline tool.
//! Cache only completed, decoded assets. Change the recipe key with bake inputs.
use super::*;
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy_lodlets::bake::{self, GpuBaker};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};
use twox_hash::XxHash3_128;

pub struct Fields {
    dir: PathBuf,
    device: RenderDevice,
    queue: RenderQueue,
    baker: Option<GpuBaker>,
    pub built: usize,
    pub reused: usize,
}
impl Fields {
    pub fn new(w: &World, root: &Path) -> Result<Self> {
        let dir = root.join("bakes/ridge");
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            device: w.resource::<RenderDevice>().clone(),
            queue: w.resource::<RenderQueue>().clone(),
            baker: None,
            built: 0,
            reused: 0,
        })
    }
    pub fn get(
        &mut self,
        key: &str,
        fingerprint: &[u8],
        edge: f32,
        source: impl FnOnce() -> Result<bake::Source>,
    ) -> Result<Voxels> {
        let mut hash = XxHash3_128::new();
        hash.write(b"ridge-v1");
        hash.write(key.as_bytes());
        hash.write(&edge.to_le_bytes());
        hash.write(fingerprint);
        let id = hash.finish_128();
        let path = self.dir.join(format!("{key}-{id:032x}.voxlets"));
        if let Ok(bytes) = fs::read(&path)
            && let Ok(data) = Voxels::decode(&bytes)
        {
            self.reused += 1;
            return Ok(data);
        }
        if self.baker.is_none() {
            self.baker = Some(GpuBaker::new(self.device.wgpu_device(), &self.queue)?);
            println!(
                "Baking geometry into {}. Future runs reuse these fields.",
                self.dir.display()
            );
        }
        let tree = matches!(key, "linden" | "pine");
        if tree {
            println!("Baking {key}, including all wood and foliage");
        }
        let prepared = source()?.prepare()?;
        let settings = bake::Settings {
            samples: if tree { 8 } else { 4 },
            ..default()
        };
        let edges = [edge, edge * 2., edge * 4., edge * 8.];
        let levels = if tree { 4 } else { 3 };
        let edges = &edges[..levels];
        // Whole linden with petioles needs a larger binding than the
        // portable minimum. Keep it usable on a smaller device too.
        let data = match self
            .baker
            .as_ref()
            .unwrap()
            .bake(&prepared, edges, settings)
        {
            Ok(data) => data,
            Err(err) if tree && err.to_string().contains("binding limit") => {
                println!("Using CPU for {key} ({err})");
                prepared.bake(edges, settings)?
            }
            Err(e) => return Err(e.context(format!("baking {key}"))),
        };
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let mut writer = BufWriter::new(fs::File::create(&tmp)?);
        data.write(&mut writer)?;
        writer.flush()?;
        drop(writer);
        fs::rename(tmp, path)?;
        self.built += 1;
        Ok(data)
    }
}

pub fn flat_color(base: Color) -> StandardMaterial {
    StandardMaterial {
        base_color: base,
        double_sided: true,
        cull_mode: None,
        perceptual_roughness: 0.82,
        reflectance: 0.3,
        ..default()
    }
}
pub fn material(w: &mut World, color: Color) -> Handle<VoxletFadeMaterial> {
    w.resource_mut::<Assets<VoxletFadeMaterial>>()
        .add(VoxletFadeMaterial {
            base: flat_color(color),
            ..default()
        })
}

pub fn patch(
    w: &mut World,
    camera: Entity,
    kind: Kind,
    mesh: Mesh,
    mat: &Handle<VoxletFadeMaterial>,
    data: Voxels,
) {
    let shape = w.resource_mut::<Assets<Mesh>>().add(mesh);
    let near = w.spawn((Mesh3d(shape), MeshMaterial3d(mat.clone()))).id();
    let field = w
        .resource_mut::<Assets<VoxletAsset>>()
        .add(VoxletAsset::from(data));
    pair(w, camera, kind, near, field);
}
pub fn pair(
    w: &mut World,
    camera: Entity,
    kind: Kind,
    near: Entity,
    field: Handle<VoxletAsset>,
) -> Entity {
    let grid = w
        .resource::<Assets<VoxletAsset>>()
        .get(&field)
        .unwrap()
        .grid(0);
    let mut vox = Voxlet::new(field);
    vox.blend_levels = true;
    vox.pixel_error = match kind {
        Kind::Hill => 2.5,
        Kind::Stone => 2.,
        _ => 1.65,
    };
    let mut pair = VoxletHandoff::for_camera(camera, near);
    pair.switch_pixels = kind.switch();
    pair.fade_pixels = kind.switch() * 0.42;
    // Count only placed scenery so unrelated entities cannot change the fade pattern.
    let placed = w.query::<&Item>().iter(w).count() as u32;
    vox.seed = Some(placed + 17);
    w.spawn((vox, pair, Item { kind, grid })).id()
}

// Encode face colours as a one-row texture. The GPU baker accepts UVs
// and texture albedo, while the source mesh uses interpolated vertex colours.
fn patch_source(s: &terrain::Surface) -> bake::Source {
    let n = s.indices.len() / 3;
    let mut vertices = Vec::with_capacity(3 * n);
    let mut faces = Vec::with_capacity(n);
    let mut texels = Vec::with_capacity(n);
    for (i, tri) in s.indices.as_chunks::<3>().0.iter().enumerate() {
        let mut rgb = Vec3::ZERO;
        let first = vertices.len() as u32;
        for &j in tri {
            rgb += Vec4::from_array(s.colors[j as usize]).truncate();
            vertices.push(bake::Vertex {
                uv: Vec2::new((i as f32 + 0.5) / n as f32, 0.5),
                ..bake::Vertex::at(s.positions[j as usize].into())
            });
        }
        texels.push(bake::Texel::new((rgb / 3.).extend(1.), Vec3::ZERO));
        faces.push([first, first + 1, first + 2]);
    }
    bake::Source::single(
        vertices,
        faces,
        bake::Material {
            width: n as u32,
            texels,
            ..bake::Material::opaque(Vec3::ONE)
        },
    )
}

// The two RAMI fixtures use a single constant bark colour. Strengthen
// only dense, pure wood cells. Mixed cells keep their measured extinction.
// This is an example policy, not a material classifier in the plugin.
fn solid_rate(k: f32, edge: f32, rgba: u32, bark: Option<u32>) -> f32 {
    let Some(wood) = bark else { return 16. / edge };
    if rgba != wood {
        return k;
    }
    let t = ((k * edge - 0.12) / 0.32).clamp(0., 1.);
    k * (1. + 6. * t * t * (3. - 2. * t))
}

// Replacing extinction invalidates the measured local substitution
// scores. Retain whole-level selection on the shared grid ladder.
pub fn shell(data: Voxels, wood: Option<Color>) -> Result<Voxels> {
    let bark = wood.map(|color| {
        let c = (color.to_linear().to_vec3() * 255.).round().as_uvec3();
        c.x | (c.y << 8) | (c.z << 16)
    });
    let mut levels = Vec::new();
    for level in data.levels() {
        let g = level.grid();
        ensure!(level.fit() == Fit::Scalar, "shell needs scalar rates");
        let mut list = Vec::with_capacity(level.occupied());
        for block in 0..g.cells() / 64 {
            let h = 3 * block as usize;
            let mut mask = u64::from(level.words()[h]) | (u64::from(level.words()[h + 1]) << 32);
            while mask != 0 {
                let i = 64 * block + mask.trailing_zeros();
                mask &= mask - 1;
                let cell = level.record(g.coords(i)).unwrap();
                let mut record = [0; 6];
                record[..4].copy_from_slice(&cell[..4]);
                record[4] = solid_rate(f32::from_bits(cell[4]), g.edge, cell[0], bark).to_bits();
                list.push((i, record));
            }
        }
        levels.push(Level::pack(g, Fit::Scalar, list)?);
    }
    let mut id = XxHash3_128::new();
    id.write(b"ridge-shell-v1");
    id.write(&data.source_hash());
    id.write(&bark.unwrap_or(u32::MAX).to_le_bytes());
    Ok(Voxels::exact(id.finish_128().to_be_bytes(), levels)?)
}

fn sections(mut surface: terrain::Surface, kind: Kind) -> Vec<terrain::Surface> {
    use std::collections::BTreeMap;
    let mut groups = BTreeMap::<(i32, i32), terrain::Surface>::new();
    let mut v = 0;
    let mut t = 0;
    for (id, (end, stop)) in std::mem::take(&mut surface.ends).into_iter().enumerate() {
        if end == v {
            continue;
        }
        let [x, _, z] = surface.positions[v];
        let span = match kind {
            Kind::Grass => 4.,
            _ => 8.,
        };
        let key = if kind == Kind::Stone {
            (id as i32, 0)
        } else {
            ((x / span).floor() as i32, (z / span).floor() as i32)
        };
        let group = groups.entry(key).or_default();
        let base = group.positions.len() as u32;
        group
            .positions
            .extend_from_slice(&surface.positions[v..end]);
        group.colors.extend_from_slice(&surface.colors[v..end]);
        group.indices.extend(
            surface.indices[t..stop]
                .iter()
                .map(|&i| i - v as u32 + base),
        );
        v = end;
        t = stop;
    }
    groups.into_values().collect()
}

pub fn scenery(w: &mut World, camera: Entity, cache: &mut Fields) -> Result<()> {
    let mat = material(w, Color::WHITE);
    let [ground, grass, shrubs, rocks] = terrain::surfaces();
    hill::spawn(w, camera, &ground)?;
    for (kind, s) in [
        (Kind::Stone, rocks),
        (Kind::Grass, grass),
        (Kind::Shrub, shrubs),
    ] {
        let groups = sections(s, kind);
        println!("{} · {} groups", kind.name(), groups.len());
        for (i, part) in groups.into_iter().enumerate() {
            let edge = match kind {
                Kind::Stone => 0.0625,
                Kind::Grass => 0.04,
                _ => 0.065,
            };
            let mut hash = XxHash3_128::new();
            hash.write(bytemuck::cast_slice(&part.positions));
            hash.write(bytemuck::cast_slice(&part.colors));
            hash.write(bytemuck::cast_slice(&part.indices));
            let data = cache.get(
                &format!("{}-{i}", kind.name()),
                &hash.finish_128().to_be_bytes(),
                edge,
                || Ok(patch_source(&part)),
            )?;
            let data = if kind == Kind::Stone {
                shell(data, None)?
            } else {
                data
            };
            patch(w, camera, kind, part.mesh(), &mat, data);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bark_boost_leaves_mixed_and_sparse_cells_alone() {
        let wood = 0x091120;
        let edge = 0.05;
        assert_eq!(solid_rate(1., edge, wood, Some(wood)), 1.);
        assert_eq!(solid_rate(10., edge, wood + 1, Some(wood)), 10.);
        assert_eq!(solid_rate(10., edge, wood, Some(wood)), 70.);
        assert_eq!(solid_rate(1., edge, wood, None), 16. / edge);
    }

    #[test]
    fn groups_retain_every_face_with_its_colours() {
        let [_, grass, shrubs, rocks] = terrain::surfaces();
        let fingerprints = |s: &terrain::Surface| {
            s.indices
                .iter()
                .map(|&id| {
                    let i = id as usize;
                    (
                        s.positions[i].map(f32::to_bits),
                        s.colors[i].map(f32::to_bits),
                    )
                })
                .collect::<Vec<_>>()
        };
        for (s, kind) in [
            (grass, Kind::Grass),
            (shrubs, Kind::Shrub),
            (rocks, Kind::Stone),
        ] {
            let mut before = fingerprints(&s);
            let groups = sections(s, kind);
            let mut after: Vec<_> = groups.iter().flat_map(fingerprints).collect();
            before.sort_unstable();
            after.sort_unstable();
            assert_eq!(before.len(), after.len());
            assert!(before == after);
        }
    }
}
