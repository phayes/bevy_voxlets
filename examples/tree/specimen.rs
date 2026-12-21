//! Small loader for the two RAMI GLBs and the three exported Procgena fixtures.
use super::{
    AlphaMode, Assets, ChildOf, Color, Entity, FoliageMaterial, Grid, Handle, Image, Mesh, Mesh3d,
    MeshMaterial3d, Options, Path, Quat, Result, StandardMaterial, Transform, ValueEnum,
    Visibility, Voxels, VoxletAsset, World, default, ensure,
};
use anyhow::Context;
use bevy::{asset::RenderAssetUsages, mesh::Indices};
use std::fs;

#[derive(Clone, Copy, ValueEnum, Debug, Eq, PartialEq)]
pub enum Specimen {
    #[value(name = "TICO5", alias = "linden")]
    Linden,
    #[value(name = "PISY5", alias = "pine")]
    Pine,
    #[value(name = "single", alias = "maple")]
    Maple,
    Cross,
    Branch,
}
impl Specimen {
    pub fn label(self) -> &'static str {
        match self {
            Self::Linden => "TICO5   /   Linden",
            Self::Pine => "PISY5   /   Scots pine",
            Self::Maple => "Maple   /   Single card",
            Self::Cross => "Maple   /   Crossed cards",
            Self::Branch => "Fir   /   Branch cards",
        }
    }
    pub fn bake(self) -> &'static str {
        match self {
            Self::Linden => "linden",
            Self::Pine => "pine",
            Self::Maple => "maple",
            Self::Cross => "cross",
            Self::Branch => "branch",
        }
    }
    pub fn tree(self) -> bool {
        matches!(self, Self::Linden | Self::Pine)
    }
}

pub struct Model {
    pub near: Entity,
    pub wood: Entity,
    pub handle: Handle<VoxletAsset>,
    pub grid: Grid,
    pub edges: Vec<f32>,
    pub count: usize,
}

fn branch(w: &mut World, parent: Entity, local: Transform) -> Entity {
    w.spawn((local, Visibility::Inherited, ChildOf(parent)))
        .id()
}

struct Primitive {
    mesh: Handle<Mesh>,
    wood: bool,
    triangles: usize,
}

enum Bark {
    Persistent(Handle<StandardMaterial>),
    Paired(Handle<FoliageMaterial>),
}
struct Materials {
    bark: Bark,
    leaves: Handle<FoliageMaterial>,
}

fn leaves(w: &mut World, material: StandardMaterial) -> Handle<FoliageMaterial> {
    w.resource_mut::<Assets<FoliageMaterial>>()
        .add(FoliageMaterial {
            base: StandardMaterial {
                double_sided: true,
                cull_mode: None,
                perceptual_roughness: 0.82,
                reflectance: 0.3,
                ..material
            },
            ..default()
        })
}

type CardAttributes = (Vec<[f32; 2]>, Vec<[f32; 4]>);

fn triangles(
    w: &mut World,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    card: Option<CardAttributes>,
) -> Result<Handle<Mesh>> {
    ensure!(
        !positions.is_empty()
            && positions.len() == normals.len()
            && !indices.is_empty()
            && indices.len().is_multiple_of(3)
            && indices.iter().all(|i| (*i as usize) < positions.len()),
        "bad triangle data"
    );
    let mut mesh = Mesh::new(
        wgpu::PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    if let Some((uv, t)) = card {
        ensure!(
            uv.len() == positions.len() && t.len() == positions.len(),
            "bad vertex attributes"
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
        mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, t);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_indices(Indices::U32(indices));
    Ok(w.resource_mut::<Assets<Mesh>>().add(mesh))
}

// Traverse both layers together, retaining the two TRS nodes per shoot.
// Decomposing their product would lose shear. All 2,499 shoots reuse one mesh.
fn attach(
    w: &mut World,
    node: gltf::Node,
    parents: [Entity; 2],
    parts: &[Vec<Primitive>],
    mat: &Materials,
) -> usize {
    let (t, q, s) = node.transform().decomposed();
    let local = Transform {
        translation: t.into(),
        rotation: Quat::from_array(q).normalize(),
        scale: s.into(),
    };
    let ids = parents.map(|parent| branch(w, parent, local));
    let mut count = 0;
    if let Some(mesh) = node.mesh() {
        for p in &parts[mesh.index()] {
            let shape = Mesh3d(p.mesh.clone());
            if p.wood {
                match &mat.bark {
                    Bark::Persistent(handle) => {
                        w.spawn((shape, MeshMaterial3d(handle.clone()), ChildOf(ids[1])));
                    }
                    Bark::Paired(handle) => {
                        w.spawn((shape, MeshMaterial3d(handle.clone()), ChildOf(ids[0])));
                        count += p.triangles;
                    }
                }
            } else {
                w.spawn((shape, MeshMaterial3d(mat.leaves.clone()), ChildOf(ids[0])));
                count += p.triangles;
            }
        }
    }
    for child in node.children() {
        count += attach(w, child, ids, parts, mat);
    }
    count
}

fn rami(w: &mut World, path: &Path, near: Entity, wood: Entity, whole: bool) -> Result<usize> {
    let file = gltf::Gltf::open(path)
        .with_context(|| format!("Load {} using docs/test-assets.md", path.display()))?;
    let bytes = file.blob.as_deref().context("Expected GLB")?;
    let mut parts = vec![];
    for mesh in file.meshes() {
        let mut row = vec![];
        for p in mesh.primitives() {
            ensure!(
                p.mode() == gltf::mesh::Mode::Triangles,
                "expected RAMI triangles"
            );
            let wood = match p.material().name() {
                Some("Wood") => true,
                Some("Foliage") => false,
                _ => anyhow::bail!("Unrecognised RAMI material"),
            };
            let r = p.reader(|b| matches!(b.source(), gltf::buffer::Source::Bin).then_some(bytes));
            let pos = r.read_positions().context("positions")?.collect();
            let normal = r.read_normals().context("normals")?.collect();
            let idx: Vec<_> = r.read_indices().context("indices")?.into_u32().collect();
            let count = idx.len() / 3;
            row.push(Primitive {
                mesh: triangles(w, pos, normal, idx, None)?,
                wood,
                triangles: count,
            });
        }
        parts.push(row);
    }
    let bark = StandardMaterial {
        base_color: Color::srgb(0.39, 0.29, 0.205),
        perceptual_roughness: 0.93,
        double_sided: true,
        cull_mode: None,
        ..default()
    };
    let mat = Materials {
        bark: if whole {
            Bark::Paired(
                w.resource_mut::<Assets<FoliageMaterial>>()
                    .add(FoliageMaterial {
                        base: bark,
                        ..default()
                    }),
            )
        } else {
            Bark::Persistent(w.resource_mut::<Assets<StandardMaterial>>().add(bark))
        },
        leaves: leaves(
            w,
            StandardMaterial {
                base_color: Color::linear_rgb(0.105, 0.32, 0.045),
                ..default()
            },
        ),
    };
    let mut count = 0;
    for node in file.scenes().next().context("no scene")?.nodes() {
        count += attach(w, node, [near, wood], &parts, &mat);
    }
    ensure!(count > 0, "no RAMI foliage");
    Ok(count)
}

#[derive(serde::Deserialize)]
struct Card {
    p: Vec<[f32; 3]>,
    n: Vec<[f32; 3]>,
    t: Vec<[f32; 4]>,
    uv: Vec<[f32; 2]>,
    i: Vec<u32>,
}
fn card(w: &mut World, folder: &Path, specimen: Specimen, near: Entity, mip: u32) -> Result<usize> {
    let name = if specimen == Specimen::Maple {
        "single"
    } else {
        specimen.bake()
    };
    let species = if specimen == Specimen::Branch {
        "fir"
    } else {
        "maple"
    };
    let source = folder.join(format!("{name}.json"));
    let row: Card = serde_json::from_slice(
        &fs::read(&source).with_context(|| format!("missing {}", source.display()))?,
    )?;
    let n = row.i.len() / 3;
    let shape = triangles(w, row.p, row.n, row.i, Some((row.uv, row.t)))?;
    let mut texture = |kind: &str| -> Result<Handle<Image>> {
        let path = folder.join(format!("{species}-{kind}-bc7-{mip}.png"));
        let data = image::open(&path).with_context(|| format!("open {}", path.display()))?;
        let im = Image::from_dynamic(data, kind == "color", RenderAssetUsages::default());
        Ok(w.resource_mut::<Assets<Image>>().add(im))
    };
    let color = texture("color")?;
    let normal = texture("normal")?;
    let material = leaves(
        w,
        StandardMaterial {
            base_color_texture: Some(color),
            normal_map_texture: Some(normal),
            alpha_mode: AlphaMode::Mask(0.5),
            ..default()
        },
    );
    w.spawn((Mesh3d(shape), MeshMaterial3d(material), ChildOf(near)));
    Ok(n)
}

pub fn load(w: &mut World, args: &Options, tip: Entity) -> Result<Model> {
    let s = args.specimen;
    let path = args.bake.clone().unwrap_or_else(|| {
        args.root
            .join(format!("bakes/production/{}.voxlets", s.bake()))
    });
    let data = Voxels::decode(
        &fs::read(&path)
            .with_context(|| format!("Bake {} first (see README.md)", path.display()))?,
    )?;
    let grid = data.levels()[0].grid();
    let edges = data.levels().iter().map(|l| l.grid().edge).collect();
    let handle = w
        .resource_mut::<Assets<VoxletAsset>>()
        .add(args.experiment.asset(&path, data)?);
    let near = branch(w, tip, Transform::IDENTITY);
    let wood = branch(w, tip, Transform::IDENTITY);
    let base = args.root.join("assets/local");
    let count = match s {
        Specimen::Linden => rami(w, &base.join("rami/TICO5.glb"), near, wood, args.whole_tree)?,
        Specimen::Pine => rami(w, &base.join("rami/PISY5.glb"), near, wood, args.whole_tree)?,
        _ => card(w, &base.join("cards"), s, near, args.mip)?,
    };
    Ok(Model {
        near,
        wood,
        grid,
        handle,
        edges,
        count,
    })
}
