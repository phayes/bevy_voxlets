//! Check that combined models preserve geometry, voxels and textures across baking and loading.
use super::*;
use glam::Vec2;
use meshlets::meshes::{self, MeshSource};
use pecania::workgroup::{Meshlet, MeshletGroup};
use std::{slice, sync::Arc};
use twox_hash::XxHash3_128;
use voxlets::{container::Table, ranges::MemoryRanges};

const SETTINGS: &str = "
voxlets: { edges: [0.1, 0.2] }
meshlets: { max_vertices: 64, max_triangles: 32, group_size: 4 }
tags:
  Wood: { keep_area: 0.5 }
  Leaf: { lod: [meshlets, voxlets], split: 1 }
";

fn bake(baker: &ModelBaker, source: &GpuSource, config: &ModelConfig) -> GpuModel {
    let plan = ModelPlan::new(&source.scene, config).unwrap();
    baker.bake(source, &plan, config).unwrap()
}

/// Selects meshlets at one error limit by checking every meshlet individually.
fn picked(meshlets: &[Meshlet], groups: &[MeshletGroup], limit: f32) -> Vec<usize> {
    let coarse = |g: u32| g == u32::MAX || groups[g as usize].error <= limit;
    let mut picked: Vec<_> = (0..meshlets.len()).collect();
    picked.retain(|&i| coarse(meshlets[i].source) && !coarse(meshlets[i].group));
    picked
}

/// Selects meshlets by checking only the groups listed for this view.
fn listed(meshlets: &[Meshlet], groups: &[MeshletGroup], listed: &[u32], limit: f32) -> Vec<usize> {
    let mut found = vec![];
    for &g in listed {
        let group = &groups[g as usize];
        let start = group.first_meshlet as usize;
        let all = start..start + group.meshlet_count as usize;
        let coarse = |g: u32| g == u32::MAX || groups[g as usize].error <= limit;
        found.extend(all.filter(|&i| coarse(meshlets[i].source)));
    }
    found.sort_unstable();
    found
}

/// The CPU's copy of one mesh in a combined model.
struct Drawn {
    vertices: Vec<Vertex>,
    /// Empty without vertex colours.
    colors: Vec<Vec3>,
    meshlets: Vec<Meshlet>,
    groups: Vec<MeshletGroup>,
    order: Vec<u32>,
    limits: std::sync::Arc<MeshletLimits>,
    lists: Vec<u32>,
    triangles: Vec<u32>,
}

impl Drawn {
    fn new(device: &w::Device, queue: &w::Queue, model: &GpuModel, mesh: usize) -> Self {
        let lod = &model.lods[model.layout.meshes[mesh].lod];
        let mut vertices: Vec<f32> = read(device, queue, &lod.vertices);
        let colors = lod.first_color.map(|first| {
            assert_eq!(first, 12 * lod.vertex_count);
            vertices.split_off(first as usize)
        });
        let colors = colors.unwrap_or_default();
        Self {
            vertices: bytemuck::cast_slice(&vertices).to_vec(),
            colors: bytemuck::cast_slice(&colors).to_vec(),
            meshlets: read(device, queue, &lod.meshlets.meshlets),
            groups: read(device, queue, &model.tables[mesh].groups),
            order: read(device, queue, &model.tables[mesh].order),
            limits: model.tables[mesh].limits.clone(),
            lists: read(device, queue, &lod.meshlets.vertices),
            triangles: read(device, queue, &lod.meshlets.triangles),
        }
    }

    /// Rotates each triangle's indices to put the smallest first while preserving winding.
    fn corners(&self, meshlet: usize) -> Vec<[u32; 3]> {
        let m = &self.meshlets[meshlet];
        let first = m.first_triangle as usize;
        let own = &self.triangles[first..first + m.triangle_count as usize];
        own.iter()
            .map(|t| {
                let at = |shift: u32| self.lists[(m.first_vertex + (t >> shift & 255)) as usize];
                let mut corners = [at(0), at(8), at(16)];
                let lowest = (0..3).min_by_key(|&k| corners[k]).unwrap();
                corners.rotate_left(lowest);
                corners
            })
            .collect()
    }

    /// Checks that both selection methods agree, then projects the triangles onto the XY plane.
    fn flat(&self, limit: f32) -> Vec<[Vec2; 3]> {
        let meshlets = picked(&self.meshlets, &self.groups, limit);
        let order = &self.order[..self.limits.groups(limit) as usize];
        assert_eq!(meshlets, listed(&self.meshlets, &self.groups, order, limit));
        assert_eq!(meshlets.len() as u32, self.limits.meshlets(limit, limit));
        let triangles = meshlets.into_iter().flat_map(|m| self.corners(m));
        let position = |v: u32| self.vertices[v as usize].position.truncate();
        triangles.map(|t| t.map(position)).collect()
    }

    /// Largest group error at or below the limit, or zero if none qualify.
    fn largest_error(&self, limit: f32) -> f32 {
        let errors = self.groups.iter().map(|g| g.error);
        errors.filter(|&e| e <= limit).fold(0., f32::max)
    }

    /// Samples both sides of each simplification threshold and the threshold itself.
    fn limits(&self) -> Vec<f32> {
        let mut limits = vec![0., f32::MAX.next_down()];
        let errors = self.groups.iter().map(|g| g.error);
        for error in errors.filter(|&e| e != f32::MAX) {
            limits.extend([error.next_down(), error, error.next_up()]);
        }
        limits.sort_by(f32::total_cmp);
        limits.dedup();
        limits
    }
}

/// Counts front faces as +1 and back faces as −1 at the point so folds cancel out.
fn covers(triangles: &[[Vec2; 3]], p: Vec2) -> i32 {
    let covers = |t: &[Vec2; 3]| {
        let sides = [0, 1, 2].map(|k| (t[(k + 1) % 3] - t[k]).perp_dot(p - t[k]));
        i32::from(sides.iter().all(|&s| s > 0.)) - i32::from(sides.iter().all(|&s| s < 0.))
    };
    triangles.iter().map(covers).sum()
}

/// Sample offset within each unit square.
const INSIDE: Vec2 = Vec2::new(0.37, 0.61);

/// Computes signed coverage at [`INSIDE`] for every square in the sheet.
fn covered(triangles: &[[Vec2; 3]], side: u32) -> Vec<i32> {
    let mut counts = vec![0; (side * side) as usize];
    for t in triangles {
        let low = t[0].min(t[1]).min(t[2]) - INSIDE;
        let high = t[0].max(t[1]).max(t[2]) - INSIDE;
        let low = low.ceil().max(Vec2::ZERO).as_uvec2();
        let high = high.floor().min(Vec2::splat(side as f32 - 1.));
        for y in low.y..(high.y + 1.) as u32 {
            for x in low.x..(high.x + 1.) as u32 {
                let p = Vec2::new(x as f32, y as f32) + INSIDE;
                counts[(y * side + x) as usize] += covers(slice::from_ref(t), p);
            }
        }
    }
    counts
}

/// Builds a bumpy sheet of `side × side` unit squares. `material(x, y)` selects each
/// square's material.
fn sheet(side: u32, material: impl Fn(u32, u32) -> usize) -> Model {
    let row = side + 1;
    let height = |x: u32, y: u32| {
        // Vary roughness across the sheet so groups lose different amounts of area.
        let noise = (x.wrapping_mul(7919) ^ y.wrapping_mul(104_729)) % 97;
        noise as f32 / 97. * x as f32 / side as f32
    };
    let vertices: Vec<_> = (0..row * row)
        .map(|i| {
            let (x, y) = (i % row, i / row);
            Vertex {
                normal: Vec3::Z,
                ..Vertex::at(Vec3::new(x as f32, y as f32, height(x, y)))
            }
        })
        .collect();
    let mut faces = vec![vec![]; 2];
    for i in 0..side * side {
        let (x, y) = (i % side, i / side);
        let a = y * row + x;
        let squares = [[a, a + 1, a + row + 1], [a, a + row + 1, a + row]];
        faces[material(x, y)].extend(squares);
    }
    let mut model = Model::default();
    for (material, faces) in faces.into_iter().enumerate() {
        model.scene.materials.push(Material::default());
        if faces.is_empty() {
            continue;
        }
        let mut part = plain(vertices.clone(), faces);
        part.scene.surfaces[0].material = material;
        part.meshes[0].material = material;
        part.scene.placements[0].surface = model.scene.surfaces.len();
        model.scene.surfaces.append(&mut part.scene.surfaces);
        model.scene.placements.append(&mut part.scene.placements);
        model.meshes.append(&mut part.meshes);
    }
    model
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn every_place_is_drawn_once_at_every_error_limit() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    const SIDE: u32 = 48;
    let model = sheet(SIDE, |_, _| 0);
    let source = baker.importer().upload(&model).unwrap().finish().unwrap();
    let mut config = ModelConfig::from_yaml(SETTINGS).unwrap();

    let free = Drawn::new(&device, &queue, &bake(&baker, &source, &config), 0);
    let areas = free.groups.iter().filter(|g| g.error != f32::MAX);
    let mut areas: Vec<_> = areas.map(|g| g.area_left).collect();
    areas.sort_by(f32::total_cmp);
    assert!(areas.len() > 20);
    // Try no area limit, then thresholds at the tenth percentile and median.
    let keeps = [0., areas[areas.len() / 10], areas[areas.len() / 2]];
    let mut fewest = vec![];
    for keep in keeps {
        config.defaults.keep_area = Some(keep);
        let model = bake(&baker, &source, &config);
        let drawn = Drawn::new(&device, &queue, &model, 0);
        let held = drawn.groups.iter().zip(&free.groups);
        let held = held.filter(|(a, b)| a.error != b.error).count();
        assert_eq!(held > 0, keep > 0., "{held} groups held back at {keep}");
        for limit in drawn.limits() {
            let counts = covered(&drawn.flat(limit), SIDE);
            // The sheet's open edge may move by up to the largest error drawn.
            let moved = drawn.largest_error(limit);
            for (i, n) in counts.into_iter().enumerate() {
                let p = Vec2::new((i as u32 % SIDE) as f32, (i as u32 / SIDE) as f32) + INSIDE;
                let to_edge = p.min(SIDE as f32 - p).min_element();
                assert!(
                    n == 1 || n == 0 && to_edge < moved,
                    "{p} covered {n} times at {limit}, keeping {keep}"
                );
            }
        }
        fewest.push(drawn.flat(f32::MAX.next_down()).len());
    }
    // Stricter area limits must retain more triangles while still allowing some simplification.
    assert!(fewest.is_sorted_by(|a, b| a < b), "{fewest:?}");
    assert!(*fewest.last().unwrap() < 2 * (SIDE * SIDE) as usize);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn neighbouring_materials_stay_joined() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    const SIDE: u32 = 32;
    // A stepped border, which simplification would otherwise cut across.
    let border = |y: u32| SIDE / 2 + y % 5;
    let model = sheet(SIDE, |x, y| usize::from(x >= border(y)));
    let source = baker.importer().upload(&model).unwrap().finish().unwrap();
    let config = ModelConfig::from_yaml(SETTINGS).unwrap();
    let model = bake(&baker, &source, &config);
    assert_eq!(model.lods.len(), 2);
    let sides = [0, 1].map(|mesh| Drawn::new(&device, &queue, &model, mesh));

    // Check the seam as each side simplifies independently. Skip its ends because the open
    // edge can move by up to the error limit.
    const MARGIN: u32 = 5;
    let most = (MARGIN as f32).next_down();
    for side in &sides {
        assert!(side.flat(most).len() < side.flat(0.).len() / 2);
    }
    let points = (MARGIN..SIDE - MARGIN).flat_map(|y| {
        let x = border(y) as f32;
        (0..25).map(move |i| {
            let step = Vec2::new((i % 5) as f32 - 2.3, (i / 5) as f32 * 0.2 + 0.07);
            Vec2::new(x, y as f32) + step
        })
    });
    let points: Vec<_> = points.collect();
    for limits in [[0., 0.], [0., most], [most, 0.], [most, most]] {
        let [mut triangles, more] = [0, 1].map(|k| sides[k].flat(limits[k]));
        triangles.extend(more);
        for &p in &points {
            assert_eq!(covers(&triangles, p), 1, "{p} at {limits:?}");
        }
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn leaves_grow_to_replace_those_that_are_gone() {
    leaves_grow(false);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn colored_leaves_keep_their_colors_as_they_grow() {
    leaves_grow(true);
}

fn leaves_grow(colored: bool) {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    const SIDE: u32 = 40;
    // Separate leaves in two trees. Only the second tree's grow.
    let leaves = (0..SIDE * SIDE).flat_map(|i| {
        let place = Vec3::new((i % SIDE) as f32, (i / SIDE) as f32, (i * 7 % 11) as f32);
        square().into_iter().map(move |mut v| {
            v.position = 0.4 * v.position + place;
            v
        })
    });
    let faces = (0..SIDE * SIDE).flat_map(|i| [[0, 1, 2], [0, 2, 3]].map(|f| f.map(|v| 4 * i + v)));
    let mut model = plain(leaves.collect(), faces.collect());
    if colored {
        let vertices = model.meshes[0].vertices.iter();
        model.meshes[0].colors = vertices.map(|v| paint(v.position)).collect();
    }
    model
        .scene
        .placements
        .push(model.scene.placements[0].clone());
    for (placement, tag) in model.scene.placements.iter_mut().zip(["Plain", "Full"]) {
        placement.node_tag = Some(tag.into());
    }
    let config = "meshlets: { max_vertices: 64, max_triangles: 32, group_size: 4 }
tags: { Plain: {}, Full: { grow: 0.9 } }";
    let config = ModelConfig::from_yaml(config).unwrap();
    let source = baker.importer().upload(&model).unwrap().finish().unwrap();
    let baked = bake(&baker, &source, &config);
    assert_eq!((source.surfaces.len(), baked.lods.len()), (1, 2));

    // Compare the area of the coarsest version of each tree.
    let tree = |model: &GpuModel, grow: f32| {
        let lods = &model.layout.lods;
        let mesh = |m: &ModelMesh| lods[m.lod].grow == grow;
        let mesh = model.layout.meshes.iter().position(mesh).unwrap();
        Drawn::new(&device, &queue, model, mesh)
    };
    let trees = [0., 0.9].map(|grow| tree(&baked, grow));
    let area = |tree: &Drawn, limit: f32| -> f32 {
        let triangles = picked(&tree.meshlets, &tree.groups, limit);
        let triangles = triangles.into_iter().flat_map(|m| tree.corners(m));
        let areas = triangles.map(|t| {
            let [a, b, c] = t.map(|v| tree.vertices[v as usize].position);
            0.5 * (b - a).cross(c - a).length()
        });
        areas.sum()
    };
    let whole = area(&trees[0], 0.);
    let [bare, full] = [0, 1].map(|i| area(&trees[i], f32::MAX.next_down()) / whole);
    eprintln!("the coarsest trees have {bare} and {full} of the area");
    assert!(bare < 0.5 && full > 0.8, "{bare} {full}");

    // The new vertices come after the original ones and only differ in their positions.
    let count = source.surfaces[0].vertex_count as usize;
    let lod = |grow| {
        baked
            .layout
            .lods
            .iter()
            .position(|l| l.grow == grow)
            .unwrap()
    };
    let [plain, grown] = [0., 0.9].map(|grow| &baked.lods[lod(grow)]);
    assert_eq!(
        (plain.vertex_count as usize, trees[0].vertices.len()),
        (count, count)
    );
    let added = grown.meshlets.grown_count as usize;
    assert!(added > 0);
    assert_eq!(grown.vertex_count as usize, count + added);
    let (originals, new) = trees[1].vertices.split_at(count);
    assert_eq!(originals, trees[0].vertices);
    let rows: Vec<[f32; 4]> = read(&device, &queue, &grown.meshlets.grown);
    assert_eq!((rows.len(), new.len()), (added, added));
    for (v, [x, y, z, from]) in new.iter().zip(rows) {
        let original = originals[from.to_bits() as usize];
        let position = Vec3::new(x, y, z);
        assert_eq!(
            *v,
            Vertex {
                position,
                ..original
            }
        );
    }
    if colored {
        // Even a vertex moved by growth keeps the colour from its original position.
        let from = trees[1].vertices.iter().take(count).copied();
        let rows: Vec<[u32; 4]> = read(&device, &queue, &grown.meshlets.grown);
        let from = from.chain(rows.iter().map(|row| originals[row[3] as usize]));
        let expected: Vec<_> = from.map(|v| paint(v.position)).collect();
        assert_eq!(trees[1].colors, expected);
        assert_eq!(trees[0].colors, expected[..count]);
    } else {
        assert!(trees.iter().all(|tree| tree.colors.is_empty()));
    }

    // Saving keeps the vertices of both trees.
    let file = baker.read(&baked, [2; 16]).unwrap();
    let bytes = file.to_bytes().unwrap();
    let back = ModelFile::from_bytes(&bytes).unwrap();
    assert!(back == file);
    let restored = baker.upload(&back).unwrap().finish().unwrap();
    for (own, grow) in trees.iter().zip([0., 0.9]) {
        let restored = tree(&restored, grow);
        assert_eq!(own.vertices, restored.vertices);
        assert_eq!(own.colors, restored.colors);
        for m in 0..own.meshlets.len() {
            assert_eq!(own.corners(m), restored.corners(m));
        }
    }

    // Reject a vertex copied from one that doesn't exist, or moved to nowhere.
    let table = Table::decode(b"LODLETS1", &bytes).unwrap();
    let good = table.sections.iter().map(|s| {
        let content = s.decode(s.within(&bytes).unwrap()).unwrap();
        let name = u64::from(s.kind) | u64::from(s.index) << 32;
        (name.to_le_bytes(), content.into_owned())
    });
    let good: Vec<Section> = good.collect();
    assert!(ModelFile::from_bytes(&assemble(&bytes[..24], &good)).unwrap() == file);
    let section = good.iter().position(|s| s.0[0] == 12).unwrap();
    for (at, value) in [(12, count as u32), (0, f32::NAN.to_bits())] {
        let mut bad = good.clone();
        bad[section].1[at..at + 4].copy_from_slice(&value.to_le_bytes());
        let error = ModelFile::from_bytes(&assemble(&bytes[..24], &bad)).unwrap_err();
        assert!(error.to_string().contains("bad vertex"), "{error}");
    }

    // Meshlets that use an added vertex the file no longer has.
    let mut bad = good.clone();
    let rows = &mut bad[section].1;
    rows.truncate(rows.len() - 16);
    let file = ModelFile::from_bytes(&assemble(&bytes[..24], &bad)).unwrap();
    let error = baker.upload(&file).unwrap().finish().err().unwrap();
    assert!(error.to_string().contains("damaged"), "{error}");

    // The box for culling has to include the larger leaves.
    let mesh = |grow: f32| {
        let found = |m: &ModelMesh| baked.layout.lods[m.lod].grow == grow;
        baked.layout.meshes.iter().position(found).unwrap()
    };
    let [small, large] = [(plain, 0.), (grown, 0.9)].map(|(lod, grow)| {
        let look = meshes::Surface {
            color: Vec4::ONE,
            cutoff: None,
            normal_scale: 1.,
            roughness: 1.,
            metallic: 0.,
            reflectance: 0.5,
            glow: Vec3::ZERO,
            double_sided: true,
            color_map: None,
            normal_map: None,
            sampler: device.create_sampler(&Default::default()),
        };
        let tables = &baked.tables[mesh(grow)];
        let source = MeshSource::new(&lod.meshlets, tables, &lod.vertices, look);
        source.unwrap().bounds
    });
    assert_eq!(small, source.scene.surfaces[0].bounds);
    let inside = |v: &Vertex| v.position.cmpge(large.0).all() && v.position.cmple(large.1).all();
    assert!(trees[1].vertices.iter().all(inside));
    assert_ne!(small, large);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn models_without_room_to_grow_can_be_saved() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let model = plain(square(), vec![[0, 1, 2], [0, 2, 3]]);
    let source = baker.importer().upload(&model).unwrap().finish().unwrap();
    let config = ModelConfig::from_yaml("defaults: { grow: 0.9 }").unwrap();
    let baked = bake(&baker, &source, &config);
    assert_eq!(baked.lods[0].meshlets.grown_count, 0);
    let file = baker.read(&baked, [4; 16]).unwrap();
    let back = ModelFile::from_bytes(&file.to_bytes().unwrap()).unwrap();
    assert!(back == file);
    let restored = baker.upload(&back).unwrap().finish().unwrap();
    assert_eq!(restored.lods[0].vertex_count, 4);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn models_can_have_thousands_of_meshes() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    const MESHES: usize = 2500;
    const MATERIALS: usize = 500;

    // Separate triangles of one object, with a wide texture for each material.
    let mut model = Model::default();
    for i in 0..MATERIALS {
        model.scene.materials.push(Material {
            color_texture: Some(i),
            ..Default::default()
        });
        model.images.push(Image {
            width: 512,
            height: 1,
            rgba: [i as u8, (i >> 8) as u8, 0, 255].repeat(512),
            srgb: true,
        });
    }
    for i in 0..MESHES {
        let mut vertices = square();
        vertices.truncate(3);
        for vertex in &mut vertices {
            vertex.position.x += 2. * i as f32;
        }
        let mut one = plain(vertices, vec![[0, 1, 2]]);
        one.scene.surfaces[0].material = i % MATERIALS;
        one.meshes[0].material = i % MATERIALS;
        one.scene.placements[0].surface = i;
        model.scene.surfaces.append(&mut one.scene.surfaces);
        model.scene.placements.append(&mut one.scene.placements);
        model.meshes.append(&mut one.meshes);
    }

    let source = baker.importer().upload(&model).unwrap().finish().unwrap();
    assert_eq!(source.surfaces.len(), MESHES);
    for i in [0, 1, MESHES / 2, MESHES - 1] {
        let found = corners(&device, &queue, &source.surfaces[i]);
        let [found, expected] = [&found, &model.meshes[i].vertices]
            .map(|v| v.iter().map(|v| v.position).collect::<Vec<_>>());
        assert_eq!(found, expected, "mesh {i}");
    }

    let baked = bake(&baker, &source, &ModelConfig::default());
    let file = baker.read(&baked, [0; 16]).unwrap();
    assert_eq!(file.images().iter().flatten().count(), MATERIALS);
    let restored = baker.upload(&file).unwrap().finish().unwrap();
    assert!(baker.read(&restored, [0; 16]).unwrap() == file);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn both_workflows_give_the_same_model() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let config = ModelConfig::from_yaml(SETTINGS).unwrap();
    let grown = grow(&device, &queue);
    let (file, _) = save(&device, &queue, &grown);
    let importer = baker.importer();
    let grown = importer.start(grown).unwrap().finish().unwrap();
    let loaded = Model::from_gltf(&file, None, &config).unwrap();
    let loaded = importer.upload(&loaded).unwrap().finish().unwrap();

    let models = [&grown, &loaded].map(|source| bake(&baker, source, &config));
    // The trees share wood and have two individual leaf parts plus one merged leaf part.
    let merges: Vec<_> = models[0].layout.parts.iter().map(|p| p.merges).collect();
    assert_eq!(merges, [2, 0, 0, 0]);
    assert_eq!(models[0].voxels.iter().flatten().count(), 3);
    let [a, b] = models.each_ref().map(|m| baker.read(m, [7; 16]).unwrap());
    assert!(a == b, "the workflows differ");

    // Both workflows must produce identical files and preserve the model on reload.
    let bytes = a.to_bytes().unwrap();
    assert!(bytes == b.to_bytes().unwrap(), "the files differ");
    let back = ModelFile::from_bytes(&bytes).unwrap();
    assert!(back == a, "the file changed something");
    assert_eq!(back.fingerprint(), [7; 16]);
    let restored = baker.upload(&back).unwrap().finish().unwrap();
    assert_eq!(restored.layout, models[0].layout);
    for mesh in 0..restored.layout.meshes.len() {
        let [x, y] = [&models[0], &restored].map(|m| Drawn::new(&device, &queue, m, mesh));
        assert_eq!(x.vertices, y.vertices);
        assert_eq!((x.colors.len(), &x.colors), (x.vertices.len(), &y.colors));
        assert_eq!((&x.groups, &x.order), (&y.groups, &y.order));
        assert_eq!(x.limits, y.limits);
        assert_eq!(x.meshlets, y.meshlets);
        assert!(!x.meshlets.is_empty());
        for m in 0..x.meshlets.len() {
            assert_eq!(x.corners(m), y.corners(m));
        }
    }
    for (x, y) in models[0].voxels.iter().zip(&restored.voxels) {
        assert_eq!(x.is_some(), y.is_some());
        for (x, y) in x.iter().zip(y) {
            assert_eq!(x.profile, y.profile);
        }
    }
    let again = baker.read(&restored, [7; 16]).unwrap();
    assert_eq!(again.voxels(), a.voxels());
    assert_eq!(again.images(), a.images());
    let pixels = [0, 1].map(|i| &a.images()[i].as_ref().unwrap().rgba[..]);
    assert_eq!(pixels, [LEAF.as_flattened(), FINISH.as_flattened()]);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn shared_voxels_hold_every_tag_and_survive_a_file() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let source = grow(&device, &queue);
    let source = baker.importer().start(source).unwrap().finish().unwrap();
    let config = ModelConfig::from_yaml(
        "voxlets: { edges: [0.1, 0.2, 0.4] }
shared: { tree: { finest: 0.2, solid: true } }
tags:
  Wood: { lod: [meshlets, tree] }
  Leaf: { lod: [meshlets, voxlets, tree], split: 1 }",
    );
    let model = bake(&baker, &source, &config.unwrap());

    // Expect the shared set first, with both wood and leaves and only the coarser voxel sizes.
    let sizes = |part: usize| {
        let voxels = model.voxels[part].as_ref()?;
        Some(
            voxels
                .levels
                .iter()
                .map(|l| l.grid.edge)
                .collect::<Vec<_>>(),
        )
    };
    let parts = &model.layout.parts;
    assert_eq!(
        (parts[0].set.as_deref(), parts[0].merges),
        (Some("tree"), 4)
    );
    assert_eq!(sizes(0).unwrap(), [0.2, 0.4]);
    let wood = parts.iter().position(|p| p.tag.as_deref() == Some("Wood"));
    let wood = wood.unwrap();
    assert_eq!(
        (sizes(wood), sizes(1).unwrap()),
        (None, vec![0.1, 0.2, 0.4])
    );
    let (low, high) = model.voxels[0]
        .as_ref()
        .unwrap()
        .profile
        .occupied_bounds(0)
        .unwrap();
    for part in [1, wood] {
        let (from, to) = model.layout.part_bounds(part);
        let middle = 0.5 * (from + to);
        assert!(
            low.cmple(middle).all() && high.cmpge(middle).all(),
            "{part}"
        );
    }
    let (from, to) = model.layout.part_bounds(wood);
    assert!(low.y < from.y + 0.2 && high.y > to.y - 0.2);

    let file = baker.read(&model, [7; 16]).unwrap();
    let back = ModelFile::from_bytes(&file.to_bytes().unwrap()).unwrap();
    assert!(back == file, "the file changed something");
    let restored = baker.upload(&back).unwrap().finish().unwrap();
    assert_eq!(restored.layout, model.layout);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn opened_files_leave_the_finer_voxels_for_later() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let source = sheet(16, |x, _| usize::from(x > 7));
    let source = baker.importer().upload(&source).unwrap();
    let source = source.finish().unwrap();
    // Use see-through voxels so the file sizes show the benefit of the compact format.
    // On this flat sheet, identical opaque voxels compress equally well in either format.
    let settings = "voxlets: { edges: [0.25, 0.5, 1.0] }
defaults: { lod: [meshlets, voxlets], solid: false, compact: ";
    let files = [false, true].map(|compact| {
        let config = ModelConfig::from_yaml(&format!("{settings}{compact} }}")).unwrap();
        baker
            .read(&bake(&baker, &source, &config), [3; 16])
            .unwrap()
    });

    let mut lengths = vec![];
    for (file, compact) in files.iter().zip([false, true]) {
        let bytes = file.to_bytes().unwrap();
        lengths.push(bytes.len());
        assert!(ModelFile::from_bytes(&bytes).unwrap() == *file);
        let opened = ModelFile::open(Arc::new(MemoryRanges(bytes.into())));
        let opened = pollster::block_on(opened).unwrap();
        assert_eq!(opened.layout(), file.layout());
        assert_eq!(opened.images(), file.images());
        for (own, all) in opened.voxels().iter().flatten().zip(file.voxels()) {
            let all = all.as_ref().unwrap().levels();
            let own = own.levels();
            assert_eq!((own.len(), own[2].words()), (3, all[2].words()));
            assert!(own[..2].iter().all(|level| level.words().is_none()));
            assert_eq!(
                [0, 1, 2].map(|k| own[k].packed()),
                [compact, compact, false]
            );
        }

        // These need all voxels, at full precision.
        assert!(opened.to_bytes().is_err());
        assert!(baker.upload(&opened).is_err());
        assert_eq!(baker.upload(file).is_ok(), !compact);
    }
    assert!(lengths[1] < lengths[0], "{lengths:?}");
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn plain_voxels_become_a_model() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let source = sheet(16, |_, _| 0);
    let source = baker.importer().upload(&source).unwrap();
    let config = "voxlets: { edges: [0.5, 1.0] }\ndefaults: { lod: [voxlets], fit: directional }";
    let config = ModelConfig::from_yaml(config).unwrap();
    let model = bake(&baker, &source.finish().unwrap(), &config);
    let voxels = baker.read(&model, [4; 16]).unwrap().voxels()[0].clone();
    let voxels = voxels.unwrap();

    let model = ModelFile::from_voxels(voxels.clone()).unwrap();
    assert_eq!(model.fingerprint(), [4; 16]);
    assert_eq!(model.voxels(), [Some(voxels)]);
    let part = &model.layout().parts[0];
    assert_eq!(
        (part.policy.lod.own, part.placements.len()),
        (Use::Voxlets, 0)
    );
    // Such a model can be saved like any other.
    let back = ModelFile::from_bytes(&model.to_bytes().unwrap()).unwrap();
    assert!(back == model);
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn plain_meshlets_keep_texture_positions_on_request() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let make = |keep_uvs| {
        let mut vertices = square();
        vertices
            .iter_mut()
            .for_each(|v| v.tangent = Vec4::new(0., 1., 0., -1.));
        let mut model = plain(vertices, vec![[0, 1, 2], [0, 2, 3]]);
        model.scene.materials[0].name = Some("Bark".into());
        model.scene.materials[0].keep_uvs = keep_uvs;
        baker.importer().upload(&model).unwrap().finish().unwrap()
    };
    let config = ModelConfig::from_yaml("keep_uvs: [Bark]").unwrap();
    let kept = |source: &GpuSource, config| {
        let model = bake(&baker, source, config);
        let vertices: Vec<Vertex> = read(&device, &queue, &model.lods[0].vertices);
        let mut kept = vertices.iter().map(|v| (v.uv.to_array(), v.tangent.w));
        kept.any(|k| k == ([1., 1.], -1.))
    };
    assert!(kept(&make(true), &config));
    assert!(!kept(&make(false), &ModelConfig::default()));

    // Baking reports the mismatch, because the vertices are already gone.
    let source = make(false);
    let plan = ModelPlan::new(&source.scene, &config).unwrap();
    let error = baker.bake(&source, &plan, &config).err().unwrap();
    assert!(error.to_string().contains("Bark"), "{error}");
}

/// File section kind, index and contents.
type Section = ([u8; 8], Vec<u8>);

/// Bytes before the table, and in each of its entries.
const FRONT: usize = 36;
const ENTRY: usize = 44;

/// Separates the signature and fingerprint from the file sections, none of which may be
/// compressed.
fn sections(bytes: &[u8]) -> (Vec<u8>, Vec<Section>) {
    let count = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    let table = FRONT + ENTRY * count;
    let mut rest = &bytes[table + 16..];
    let entries = bytes[FRONT..table].chunks(ENTRY).map(|entry| {
        assert_eq!(entry[8..12], [0; 4]);
        let length = u64::from_le_bytes(entry[12..20].try_into().unwrap());
        let (content, tail) = rest.split_at(length as usize);
        rest = tail;
        (entry[..8].try_into().unwrap(), content.to_vec())
    });
    let entries = entries.collect();
    (bytes[..24].to_vec(), entries)
}

/// Puts a file together again with correct checksums. Everything but the last section is needed
/// to start drawing.
fn assemble(start: &[u8], sections: &[Section]) -> Vec<u8> {
    let sum = |bytes: &[u8]| XxHash3_128::oneshot(bytes).to_le_bytes();
    let mut bytes = start.to_vec();
    bytes.extend((sections.len() as u32).to_le_bytes());
    let needed = &sections[..sections.len() - 1];
    let needed: usize = needed.iter().map(|s| s.1.len()).sum();
    let table = FRONT + ENTRY * sections.len() + 16;
    bytes.extend(((table + needed) as u64).to_le_bytes());
    for (name, content) in sections {
        let length = (content.len() as u64).to_le_bytes();
        bytes.extend(name);
        bytes.extend([0; 4]);
        bytes.extend([length, length].as_flattened());
        bytes.extend(sum(content));
    }
    bytes.extend(sum(&bytes));
    bytes.extend(sections.iter().flat_map(|s| &s.1));
    bytes
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn damaged_files_are_errors() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let mut model = plain(square(), vec![[0, 1, 2], [0, 2, 3]]);
    model.scene.materials[0].color_texture = Some(0);
    model.meshes[0].colors = vec![Vec3::new(3., 0.5, 0.); 4];
    model.images.push(Image {
        width: 2,
        height: 2,
        rgba: vec![255; 16],
        srgb: true,
    });
    // Opaque voxels this large could leave out the whole square, and then there is less to damage.
    let config = "voxlets: { edges: [0.5, 1.0] }
defaults: { lod: [meshlets, voxlets], solid: false }";
    let config = ModelConfig::from_yaml(config).unwrap();
    let source = baker.importer().upload(&model).unwrap().finish().unwrap();
    let model = bake(&baker, &source, &config);
    let file = baker.read(&model, [1; 16]).unwrap();
    let bytes = file.to_bytes().unwrap();
    eprintln!("{} bytes", bytes.len());

    // Check single-byte changes, truncation at every offset and a trailing byte.
    for i in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[i] ^= 1;
        assert!(ModelFile::from_bytes(&bad).is_err(), "byte {i}");
        assert!(ModelFile::from_bytes(&bytes[..i]).is_err(), "{i} bytes");
    }
    assert!(ModelFile::from_bytes(&[&bytes[..], &[0]].concat()).is_err());

    // Recompute checksums so the loader must detect invalid section contents.
    let (start, good) = sections(&bytes);
    assert_eq!(assemble(&start, &good), bytes);
    let last = good.len() - 1;
    for i in 0..good.len() {
        let mut missing = good.clone();
        missing.remove(i);
        let mut twice = good.clone();
        twice.insert(i, good[i].clone());
        let mut swapped = good.clone();
        swapped.swap(i, if i == last { 0 } else { i + 1 });
        let mut short = good.clone();
        short[i].1.pop();
        let mut empty = good.clone();
        empty[i].1.clear();
        for (kind, bad) in [missing, twice, swapped, short, empty].iter().enumerate() {
            let bad = ModelFile::from_bytes(&assemble(&start, bad));
            assert!(bad.is_err(), "section {i}, change {kind}");
        }
    }

    // Reject meshlet tables inconsistent with the model or with one another.
    let find = |kind| good.iter().position(|s| s.0[0] == kind).unwrap();
    let fails = |section: usize, change: &dyn Fn(&mut Vec<u8>), reason: &str| {
        let mut bad = good.clone();
        change(&mut bad[section].1);
        let error = ModelFile::from_bytes(&assemble(&start, &bad));
        let error = error.unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    };
    let more = |bytes: &mut Vec<u8>| {
        let text = String::from_utf8(std::mem::take(bytes)).unwrap();
        let changed = text.replace("\"triangles\":2", "\"triangles\":3");
        assert_ne!(text, changed);
        *bytes = changed.into_bytes();
    };
    fails(find(1), &more, "2 triangles instead of 3");
    let row = |bytes: &mut Vec<u8>| bytes.extend([0; 16]);
    fails(find(7), &row, "wrong number of meshlets");
    fails(find(7), &|b| b[0] ^= 1, "wrong size");
    let word = |bytes: &mut Vec<u8>| bytes.extend([0; 4]);
    fails(find(8), &word, "wrong length");
    let color = |bytes: &mut Vec<u8>| bytes.extend([0; 12]);
    fails(find(13), &color, "wrong number of vertex colours");
    for value in [-1., f32::NAN, 1e6] {
        let change = |b: &mut Vec<u8>| b[4..8].copy_from_slice(&f32::to_le_bytes(value));
        fails(find(13), &change, "a vertex colour is negative");
    }

    // Each voxel level has a section of its own at the end, coarsest first.
    let levels = file.voxels()[0].as_ref().unwrap().levels();
    assert_eq!(levels.len(), 2);
    for (section, level) in good[last - 1..].iter().zip(levels.iter().rev()) {
        assert_eq!(section.0[0], 10);
        let words = level.words().unwrap();
        assert_eq!(section.1, bytemuck::cast_slice::<u32, u8>(words));
    }
    // One voxel fewer than there are.
    fails(find(9), &|b| b[56] -= 1, "occupancy");
    let fit = |bytes: &mut Vec<u8>| {
        let text = String::from_utf8(std::mem::take(bytes)).unwrap();
        let changed = text.replace("\"scalar\"", "\"directional\"");
        assert_ne!(text, changed);
        *bytes = changed.into_bytes();
    };
    fails(find(1), &fit, "voxels don't match its settings");

    // Meshlets that use a vertex the file no longer has.
    let mut bad = good.clone();
    let vertices = &mut bad[find(2)].1;
    vertices.truncate(vertices.len() - size_of::<Vertex>());
    bad[find(13)].1.truncate(3 * size_of::<Vec3>());
    let file = ModelFile::from_bytes(&assemble(&start, &bad)).unwrap();
    let error = baker.upload(&file).unwrap().finish().err().unwrap();
    assert!(error.to_string().contains("damaged"), "{error}");

    // Some compressed data errors only become visible during decoding.
    let stream = good.iter().position(|s| s.0[0] == 8).unwrap();
    let mut caught = 0;
    for i in 0..good[stream].1.len() {
        let mut bad = good.clone();
        bad[stream].1[i] ^= 0xff;
        let file = ModelFile::from_bytes(&assemble(&start, &bad)).unwrap();
        let result = baker.upload(&file).unwrap().finish();
        caught += usize::from(result.is_err_and(|e| e.to_string().contains("damaged")));
    }
    assert!(caught > 0, "no damage was noticed");
}

/// Returns the shader's shared index for each input position.
fn join(device: &w::Device, queue: &w::Queue, positions: &[Vec4], steps: f64) -> Vec<u32> {
    let module = device.create_shader_module(w::ShaderModuleDescriptor {
        label: None,
        source: w::ShaderSource::Wgsl(SPLIT.into()),
    });
    let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("join"),
        compilation_options: w::PipelineCompilationOptions {
            constants: &[("0", steps)],
            ..Default::default()
        },
        cache: None,
    });
    let count = positions.len() as u32;
    let params = [1 << 20, count, 0, 0, 0, 2 * count, 0, 0];
    let params = device.create_buffer_init(&w::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&params),
        usage: U::UNIFORM,
    });
    let zeros = |words: u32| buffer(device, &vec![0; 4 * words as usize]);
    let list = buffer(device, bytemuck::cast_slice(positions));
    let (table, joined) = (zeros(2 * count), zeros(count));
    let entries = [(0, &params), (2, &list), (7, &table), (8, &joined)];
    let entries = entries.map(|(binding, buffer)| w::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    });
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
    }
    queue.submit([encoder.finish()]).unwrap();
    read(device, queue, &joined)
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn equal_positions_are_joined_whatever_the_sign_of_zero() {
    let (device, queue) = open();
    // Repeat each grid point for all eight sign combinations of zero in x, y and z.
    let positions: Vec<_> = (0..8 * 9 * 9 * 9)
        .map(|i| {
            let zero = |bit: u32| if (i % 8) >> bit & 1 == 1 { -0. } else { 0. };
            let at = i / 8;
            let cell = [at % 9, at / 9 % 9, at / 81];
            let at = |k: usize| match cell[k] {
                4 => zero(k as u32),
                x => x as f32 - 4.,
            };
            Vec4::new(at(0), at(1), at(2), 0.)
        })
        .collect();
    let joined = join(&device, &queue, &positions, 65536.);
    let mut seen = HashSet::new();
    for (i, own) in joined.chunks(8).enumerate() {
        assert!(own.iter().all(|&j| j == own[0]), "{i}: {own:?}");
        assert_eq!(own[0] as usize / 8, i);
        assert!(seen.insert(own[0]));
    }

    // An unfinished search must return the sentinel index.
    let joined = join(&device, &queue, &positions, 0.);
    assert!(joined.iter().all(|&j| j == u32::MAX));
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn other_texture_formats_are_converted_to_save_them() {
    let (device, queue) = open();
    let baker = ModelBaker::new(&device, &queue).unwrap();
    let half = |x: f32| half::f16::from_f32(x).to_bits();
    let pixels = [[1., 0.5, 0., 0.25], [0., 0.2, 1., 1.]].map(|p| p.map(half));
    let size = w::Extent3d {
        width: 2,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture_with_data(
        &queue,
        &w::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba16Float,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        Default::default(),
        bytemuck::cast_slice(&pixels),
    );
    let view = texture.create_view(&Default::default());
    let buffer = |bytes: &[u8]| Region::from(buffer(&device, bytes));
    // Interpret one image as opaque colour, masked colour and a normal map.
    let colors = |cutoff| Material {
        color_texture: Some(usize::from(cutoff > 0.)),
        cutoff: (cutoff > 0.).then_some(cutoff),
        ..Default::default()
    };
    let bumps = Material {
        normal_texture: Some(2),
        ..Default::default()
    };
    let model = GeneratedModel {
        materials: vec![colors(0.), colors(0.5), bumps],
        textures: vec![view.clone(), view.clone(), view],
        meshes: (0..3)
            .map(|material| GeneratedMesh {
                name: None,
                vertices: buffer(bytemuck::cast_slice(&square())),
                colors: None,
                vertex_count: 4,
                indices: Some(buffer(bytemuck::cast_slice(&[0u32, 1, 2, 0, 2, 3]))),
                triangles: TriangleCount::Known(2),
                material: TriangleMaterial::One(material),
            })
            .collect(),
        placements: (0..3)
            .map(|mesh| GeneratedPlacement {
                mesh,
                transform: Mat4::IDENTITY,
                color: None,
                name: None,
                tag: None,
            })
            .collect(),
    };
    let source = baker.importer().start(model).unwrap().finish().unwrap();
    let model = bake(&baker, &source, &ModelConfig::default());
    let file = baker.read(&model, [0; 16]).unwrap();
    let images: Vec<_> = file.images().iter().flatten().collect();
    let expected = [
        [[255, 188, 0, 255], [0, 124, 255, 255]],
        [[255, 188, 0, 64], [0, 124, 255, 255]],
        [[255, 128, 0, 64], [0, 51, 255, 255]],
    ];
    assert_eq!(images.len(), 3);
    for (image, expected) in images.iter().zip(expected) {
        assert_eq!((image.width, image.height), (2, 1));
        for (x, y) in image.rgba.iter().zip(expected.as_flattened()) {
            assert!(x.abs_diff(*y) <= 1, "{:?} and {expected:?}", image.rgba);
        }
    }
    assert_eq!([0, 1, 2].map(|i| images[i].srgb), [true, true, false]);
}
