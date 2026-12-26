//! Checks voxels against images that are calculated here, without any of the library's code.
use super::*;
use bevy::{
    light::Cascades,
    math::{DMat4, DVec3, DVec4},
};
use bevy_lodlets::{CameraQuality, ViewQuality};
use lodlets::StoredVoxels;
use lodlets::voxels::{Fit, Grid, Level, Voxels};
use std::collections::HashSet;

/// One color for each voxel size, so that an image shows which size was drawn.
const COLORS: [u32; 4] = [0x0000ff, 0x00ff00, 0xff0000, 0x00ffff];
/// The largest voxel to draw, in pixels.
const LARGEST: f64 = 3.;

pub(super) fn verify(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    let settings = *check.app.world().resource::<LodDrawSettings>();
    let quality = ViewQuality {
        voxel_size: LARGEST as f32,
        shadow_voxel_size: LARGEST as f32,
        ..default()
    };
    let camera = check.camera;
    let world = check.app.world_mut();
    world.entity_mut(camera).insert(CameraQuality(quality));
    traced(check)?;
    walk(check)?;
    layers(check)?;
    pan(check)?;
    behind(check)?;
    first_frame(check, baker)?;
    prepass(check)?;
    check.app.insert_resource(settings);
    let world = check.app.world_mut();
    world.entity_mut(camera).remove::<CameraQuality>();
    Ok(())
}

/// Voxels of one size.
struct Cells {
    grid: Grid,
    /// The lowest corner of every occupied voxel.
    corners: Vec<DVec3>,
}

/// Solid voxels in four sizes, scattered separately for each size. Their surfaces all face
/// along Z.
fn scattered() -> Result<(Voxels, Vec<Cells>)> {
    let mut state = 11;
    let mut grid = Grid {
        lower: Vec3::splat(-0.4),
        edge: 0.025,
        dims: UVec3::splat(32),
    };
    let (mut levels, mut cells) = (vec![], vec![]);
    for (color, share) in COLORS.into_iter().zip([0.04, 0.08, 0.15, 0.3]) {
        let filled: Vec<_> = (0..grid.cells())
            .filter(|_| random(&mut state) < share)
            .collect();
        // Dense enough to stop every ray at the first voxel. The spread of directions is 1 along
        // Z and 1/1024 along X and Y, as half floats.
        let record = [color, 0x1400, 0x14000000, 0x3c000000, 1e9f32.to_bits(), 0];
        let records = filled.iter().map(|&i| (i, record));
        levels.push(Level::pack(grid, Fit::Scalar, records)?);
        let corner = |i| {
            let steps = grid.coords(i).as_dvec3() * f64::from(grid.edge);
            grid.lower.as_dvec3() + steps
        };
        let corners = filled.into_iter().map(corner).collect();
        cells.push(Cells { grid, corners });
        grid = lodlets::voxels::cluster_grid(grid);
    }
    Ok((Voxels::new([3; 16], levels)?, cells))
}

fn add(check: &mut Check, voxels: &Voxels) -> Result<Handle<LodModelAsset>> {
    let file = ModelFile::from_voxels(StoredVoxels::new(voxels, false))?;
    Ok(check.add(file))
}

/// Transforms of a parent and its child. Together they can also shear and mirror.
type Pose = [Transform; 2];

fn poses() -> [Pose; 4] {
    let turned = |x, y, z| Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, x, y, z));
    let stretched = Transform::from_scale(Vec3::new(1.15, 0.93, 0.5));
    [
        [default(), Transform::from_scale(Vec3::splat(0.7))],
        [
            stretched.with_translation(Vec3::new(0.2, 0.1, -0.2)),
            turned(0.4, 0.8, 0.3),
        ],
        [
            Transform::from_xyz(-0.25, -0.1, 0.2).with_scale(Vec3::new(-0.6, 0.5, 0.4)),
            turned(0.1, -0.5, 0.),
        ],
        [
            Transform::from_xyz(0.1, 0.3, 0.1).with_scale(Vec3::splat(0.3)),
            turned(1., 2., -0.7),
        ],
    ]
}

fn spawn(world: &mut World, asset: &Handle<LodModelAsset>, pose: Pose, seed: u32) -> Entity {
    let parent = world.spawn((pose[0], Visibility::Inherited)).id();
    let mut model = LodModel::new(asset.clone());
    model.seed = Some(seed);
    world.spawn((model, pose[1], ChildOf(parent)));
    parent
}

/// The matrices from world to clip space for the camera and the shadow map.
fn views(check: &mut Check) -> Result<[DMat4; 2]> {
    let camera = check.camera;
    let world = check.app.world_mut();
    let own = world.get::<Camera>(camera).unwrap().clip_from_view();
    let place = world.get::<GlobalTransform>(camera).unwrap().to_matrix();
    let mut lights = world.query::<&Cascades>();
    let light = &lights.single(world)?.cascades[&camera][0];
    Ok([
        own.as_dmat4() * place.as_dmat4().inverse(),
        light.clip_from_world.as_dmat4(),
    ])
}

/// Predicts the voxel size to draw: the largest one within the limit. The previous choice
/// `last` stays until it is 10% too large, or until a larger one is 10% below the limit.
fn level(clip: DMat4, cells: &[Cells], last: Option<usize>) -> usize {
    let grid = cells[0].grid;
    let half = 0.5 * f64::from(grid.edge) * grid.dims.as_dvec3();
    let w = (clip * (grid.lower.as_dvec3() + half).extend(1.)).w;
    let across = [clip.row(0), clip.row(1)].map(|row| row.truncate().length());
    let pixels = across[0].max(across[1]) * f64::from(SIDE) / (2. * w);
    let fits = |k: usize| {
        let margin = match last {
            Some(last) if k <= last => 1.1,
            Some(_) => 0.9,
            None => 1.,
        };
        f64::from(cells[k].grid.edge) * pixels <= LARGEST * margin
    };
    (0..cells.len()).rev().find(|&k| fits(k)).unwrap_or(0)
}

/// What a pixel should show.
#[derive(Clone, Copy, Debug)]
struct Seen {
    depth: f64,
    /// Which size of voxel, starting with the finest.
    size: usize,
    normal: DVec3,
}

/// Finds the nearest voxel for every pixel. Pass each object's transform and size of voxels.
/// In a shadow map, voxels in front of the near plane count too.
fn trace(
    clip: DMat4,
    shadow: bool,
    objects: &[(DMat4, usize)],
    cells: &[Cells],
) -> Vec<Option<Seen>> {
    let world_from_clip = clip.inverse();
    let point = |x: f64, y: f64, z: f64| {
        let p = world_from_clip * DVec4::new(x, y, z, 1.);
        p.truncate() / p.w
    };
    // Where a ray enters and leaves a box, in steps of `d`.
    let cross = |o: DVec3, inverse: DVec3, low: DVec3, size: DVec3| {
        let [a, b] = [(low - o) * inverse, (low + size - o) * inverse];
        (a.min(b).max_element(), a.max(b).min_element())
    };
    let nearest = if shadow { f64::NEG_INFINITY } else { 0. };
    let objects: Vec<_> = objects.iter().map(|&(m, k)| (m.inverse(), k)).collect();
    let pixel = |i: u32| {
        let at = |i: u32| (f64::from(i) + 0.5) / f64::from(SIDE) * 2. - 1.;
        let (x, y) = (at(i % SIDE), -at(i / SIDE));
        let start = point(x, y, 1.);
        let along = point(x, y, 0.5) - start;
        let mut best = None;
        let mut first = f64::INFINITY;
        for &(local, k) in &objects {
            let own = &cells[k];
            let (o, d) = (
                local.transform_point3(start),
                local.transform_vector3(along),
            );
            let inverse = d.recip();
            let edge = f64::from(own.grid.edge);
            let whole = own.grid.dims.as_dvec3() * edge;
            let (enter, leave) = cross(o, inverse, own.grid.lower.as_dvec3(), whole);
            if enter.max(nearest) >= leave {
                continue;
            }
            for &corner in &own.corners {
                let (enter, leave) = cross(o, inverse, corner, DVec3::splat(edge));
                let enter = enter.max(nearest);
                if enter < leave && enter < first {
                    first = enter;
                    best = Some((local, k));
                }
            }
        }
        let (local, size) = best?;
        let p = clip * (start + along * first).extend(1.);
        // Rows of the inverse turn normals to world space. Surfaces face the viewer.
        let normal = local.row(2).truncate().normalize();
        let seen = Seen {
            depth: (p.z / p.w).min(1.),
            size,
            normal: -normal * normal.dot(along).signum(),
        };
        // Nothing is drawn beyond the far plane.
        (seen.depth > 0.).then_some(seen)
    };
    (0..SIDE * SIDE).map(pixel).collect()
}

/// Compares an image's camera or shadow part with [`trace`]. Rounding may decide which voxel
/// a ray hits at an edge. Returns the number of covered pixels.
fn same(image: &Pixels, expected: &[Option<Seen>], shadow: bool, name: &str) -> Result<usize> {
    let number = |word: u32| f64::from(f32::from_bits(word));
    let mut apart = vec![];
    for (i, (pixel, &seen)) in image.iter().zip(expected).enumerate() {
        let depth = number(pixel[if shadow { 4 } else { 0 }]);
        let normal = 2. * DVec3::from_array([12, 13, 14].map(|k| number(pixel[k]))) - 1.;
        let alike = seen.map_or(depth == 0., |seen| {
            let surface =
                pixel[8] & 0xffffff == COLORS[seen.size] && normal.distance(seen.normal) < 0.02;
            (depth - seen.depth).abs() < 2e-5 && (shadow || surface)
        });
        if !alike {
            apart.push((i, depth, normal, seen));
        }
    }
    let covered = expected.iter().flatten().count();
    ensure!(
        apart.len() <= 1 + covered / 200,
        "{name}: {} of {covered} pixels differ, such as {:?}",
        apart.len(),
        &apart[..4.min(apart.len())]
    );
    Ok(covered)
}

/// Every pixel must show the first voxel along its ray, for turned, sheared and mirrored
/// objects in camera images and shadow maps.
fn traced(check: &mut Check) -> Result<()> {
    let (voxels, cells) = scattered()?;
    let asset = add(check, &voxels)?;
    check.streams = true;
    let mut covered = [0; 2];
    for shot in &shots()[..2] {
        check.look(shot);
        for (i, &pose) in poses().iter().enumerate() {
            let image = check.film(|world, parent| {
                let own = spawn(world, &asset, pose, 5);
                world.entity_mut(own).insert(ChildOf(parent));
            })?;
            let m = [step(), pose[0], pose[1]].map(|t| t.to_matrix().as_dmat4());
            let still = m[1] * m[2];
            let m = m[0] * still;
            for (view, clip) in views(check)?.into_iter().enumerate() {
                let shadow = view == 1;
                // The object stood still before the frame that was read.
                let before = level(clip * still, &cells, None);
                let k = level(clip * m, &cells, Some(before));
                let expected = trace(clip, shadow, &[(m, k)], &cells);
                let title = format!("{}, pose {i}, shadow {shadow}, size {k}", shot.name);
                covered[view] += same(&image, &expected, shadow, &title)?;
            }
        }
    }
    check.streams = false;
    ensure!(
        covered[0] > 20_000 && covered[1] > 3_000,
        "too little: {covered:?}"
    );
    println!("Voxels match images traced on the CPU, in the camera and in shadows.");
    Ok(())
}

/// Moves the camera away and back. Voxel sizes must change at the right distances, and keep
/// the last size within a margin.
fn walk(check: &mut Check) -> Result<()> {
    let (voxels, cells) = scattered()?;
    let asset = add(check, &voxels)?;
    let world = check.app.world_mut();
    let entities = poses().map(|pose| spawn(world, &asset, pose, 5));
    let objects = poses().map(|pose| {
        let [a, b] = pose.map(|t| t.to_matrix().as_dmat4());
        a * b
    });

    let shot = shots().remove(1);
    let steps: Vec<_> = (0..20).chain((0..20).rev()).collect();
    let mut last = [[None; 2]; 4];
    let mut seen = HashSet::new();
    let mut chosen = vec![];
    for (i, &step) in steps.iter().enumerate() {
        check.look(&joined::away(shot.clone(), 1.2 * 1.15f32.powi(step)));
        if i == 0 {
            check.wait()?;
            check.stream()?;
        }
        check.app.update();
        let image = check.read()?;
        for (view, clip) in views(check)?.into_iter().enumerate() {
            let mut drawn = vec![];
            for (m, last) in objects.iter().zip(&mut last) {
                let k = level(clip * *m, &cells, last[view]);
                last[view] = Some(k);
                drawn.push((*m, k));
            }
            let expected = trace(clip, view == 1, &drawn, &cells);
            same(
                &image,
                &expected,
                view == 1,
                &format!("step {i}, view {view}"),
            )?;
            if view == 0 {
                seen.extend(drawn.iter().map(|&(_, k)| k));
                chosen.push(drawn.iter().map(|&(_, k)| k).collect::<Vec<_>>());
            }
        }
    }
    let kept = chosen
        .iter()
        .zip(chosen.iter().rev())
        .filter(|(a, b)| a != b);
    ensure!(
        seen.len() == cells.len() && kept.count() > 0,
        "too few changes of size: {chosen:?}"
    );
    for entity in entities {
        check.app.world_mut().despawn(entity);
    }
    check.app.update();
    println!("Voxel sizes change at the expected distances, in both directions.");
    Ok(())
}

/// A single large voxel that stops half the light.
fn veil(check: &mut Check) -> Result<Handle<LodModelAsset>> {
    let grid = Grid {
        lower: Vec3::splat(-0.5),
        edge: 1.,
        dims: UVec3::splat(4),
    };
    let half = std::f32::consts::LN_2.to_bits();
    let record = [0x00ff00, 0x3c00, 0x3c000000, 0x3c000000, half, 0];
    let level = Level::pack(grid, Fit::Scalar, [(0, record)])?;
    add(check, &Voxels::new([4; 16], vec![level])?)
}

/// Draws a few frames without any movement and returns the last one.
fn still(check: &mut Check) -> Result<Pixels> {
    check.wait()?;
    check.stream()?;
    for _ in 0..3 {
        check.app.update();
    }
    check.read()
}

/// Several half-transparent objects in a row must each stop half of the remaining light,
/// whatever order they are drawn in and however they are stretched or mirrored.
fn layers(check: &mut Check) -> Result<()> {
    let asset = veil(check)?;
    check.look(&shots()[0]);
    let pose = |i: u32| {
        // The first object keeps its shape. The others lie behind it.
        let shape = if i == 0 {
            Vec3::ONE
        } else {
            Vec3::new(-1., 1., 0.5 + 0.1 * i as f32)
        };
        Transform::from_xyz(0., 0., -0.32 * i as f32).with_scale(shape)
    };
    let image = |check: &mut Check, order: &mut dyn Iterator<Item = u32>| -> Result<Pixels> {
        let world = check.app.world_mut();
        let spawned: Vec<_> = order
            .map(|i| spawn(world, &asset, [pose(i), default()], 73 + 977 * i))
            .collect();
        let image = still(check)?;
        for entity in spawned {
            check.app.world_mut().despawn(entity);
        }
        check.app.update();
        Ok(image)
    };

    let first = image(check, &mut (0..1))?;
    for (count, tolerance) in [(1, 0.02), (2, 0.02), (4, 0.01), (9, 0.001)] {
        let all = image(check, &mut (0..count))?;
        let again = image(check, &mut (0..count).rev())?;
        ensure!(all == again, "{count} objects: the order matters");
        let open = all.iter().filter(|p| p[0] == 0).count() as f32 / all.len() as f32;
        let expected = 0.5f32.powi(count as i32);
        ensure!(
            (open - expected).abs() < tolerance,
            "{count} objects leave {open} open instead of {expected}"
        );
        for (one, all) in first.iter().zip(&all) {
            let depth = |p: &[u32; 16]| f32::from_bits(p[0]);
            ensure!(
                depth(all) >= depth(one),
                "{count} objects: something behind the first one replaced it"
            );
        }
    }
    println!("Objects in a row stop the right share of light in any order.");
    Ok(())
}

/// Without temporal sampling, the pattern of a half-transparent object must move with it.
fn pan(check: &mut Check) -> Result<()> {
    const PIXELS: usize = 8;
    let settings = *check.app.world().resource::<LodDrawSettings>();
    let mut own = check.app.world_mut().resource_mut::<LodDrawSettings>();
    own.sampling = LodSampling::Instance;
    let asset = veil(check)?;
    let entity = spawn(check.app.world_mut(), &asset, default(), 73);
    let mut shot = shots().remove(0);
    check.look(&shot);
    let before = still(check)?;
    // The view is one unit wide.
    shot.camera.translation.x += PIXELS as f32 / SIDE as f32;
    check.look(&shot);
    let after = still(check)?;
    check.app.world_mut().despawn(entity);
    check.app.insert_resource(settings);

    let side = SIDE as usize;
    let mut hits = 0;
    for (before, after) in before.chunks(side).zip(after.chunks(side)) {
        for (a, b) in before[PIXELS..].iter().zip(after) {
            ensure!(a[0] == b[0], "the pattern stayed on the screen");
            hits += usize::from(a[0] != 0);
        }
    }
    let share = hits as f32 / (side * (side - PIXELS)) as f32;
    ensure!((share - 0.5).abs() < 0.02, "{share} is covered, not half");
    println!("The pattern of samples moves with an object.");
    Ok(())
}

/// An ordinary Bevy mesh in front of, inside or behind voxels must hide exactly what is
/// behind it, whether or not rays stop at its depth.
fn behind(check: &mut Check) -> Result<()> {
    let asset = veil(check)?;
    check.look(&shots()[0]);
    let clip = |check: &mut Check, on| {
        let mut own = check.app.world_mut().resource_mut::<LodDrawSettings>();
        std::mem::replace(&mut own.opaque_depth_clipping, on)
    };
    let own = clip(check, true);

    let veil = |world: &mut World| spawn(world, &asset, default(), 73);
    let entity = veil(check.app.world_mut());
    let voxels = still(check)?;
    check.app.world_mut().despawn(entity);
    for (x, z) in [(0., 1.), (-0.037, 0.1), (0.28, -1.)] {
        let world = check.app.world_mut();
        let mesh = Cuboid::new(0.25, 1., 0.1);
        let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
        let paint = StandardMaterial::from_color(Color::srgb(1., 0., 0.));
        let mut materials = world.resource_mut::<Assets<StandardMaterial>>();
        let paint = MeshMaterial3d(materials.add(paint));
        let pole = world.spawn((Mesh3d(mesh), paint, Transform::from_xyz(x, 0., z)));
        let pole = pole.id();
        let alone = still(check)?;

        let entity = veil(check.app.world_mut());
        for on in [true, false] {
            clip(check, on);
            let image = still(check)?;
            let mut owned = [0; 2];
            for (i, ((pixel, a), b)) in image.iter().zip(&voxels).zip(&alone).enumerate() {
                let depth = |p: &[u32; 16], k: usize| f32::from_bits(p[k]);
                let nearer = usize::from(depth(b, 0) > depth(a, 0));
                let expected = [a, b][nearer];
                ensure!(
                    pixel[..4] == expected[..4] && pixel[8..] == expected[8..],
                    "pixel {i} shows the wrong thing with the mesh at {x}, {z}, clipping {on}"
                );
                ensure!(
                    depth(pixel, 4) == depth(a, 4).max(depth(b, 4)),
                    "pixel {i} has the wrong shadow with the mesh at {x}, {z}, clipping {on}"
                );
                owned[nearer] += usize::from(expected[0] != 0);
            }
            ensure!(owned.iter().all(|&n| n > 500), "too little: {owned:?}");
        }
        for entity in [entity, pole] {
            check.app.world_mut().despawn(entity);
        }
    }
    clip(check, own);
    check.app.update();
    println!("Ordinary meshes and voxels hide each other.");
    Ok(())
}

/// A model that moves while it changes from triangles to voxels must keep its motion.
fn first_frame(check: &mut Check, baker: &ModelBaker) -> Result<()> {
    /// How far the model moves. The view is one unit wide.
    const SHIFT: f32 = 0.125;
    let model: GpuModel =
        rock(12, false).bake_with(baker, &joined::settings("meshlets, voxlets"))?;
    let asset = check.add(model);
    check.look(&shots()[0]);
    let mut model = LodModel::new(asset);
    (model.seed, model.mode) = (Some(5), HandoffMode::Mesh);
    let start = Transform::from_xyz(-SHIFT, 0., 0.);
    let entity = check.app.world_mut().spawn((model, start)).id();
    let triangles = still(check)?;

    let mut own = check.app.world_mut().entity_mut(entity);
    own.get_mut::<LodModel>().unwrap().mode = HandoffMode::Voxels;
    own.get_mut::<Transform>().unwrap().translation = Vec3::ZERO;
    check.app.update();
    let image = check.read()?;
    let settled = still(check)?;
    ensure!(
        check.stats().camera_voxels == 1 && check.stats().camera_meshlets == 0,
        "the last frame doesn't show voxels alone"
    );
    let mut pairs = image.iter().zip(&settled);
    ensure!(
        pairs.all(|(a, b)| a[0] == b[0] && a[8..] == b[8..]),
        "the first frame doesn't show the voxels"
    );
    let covered = |image: &Pixels| image.iter().filter(|p| p[0] != 0).count();
    let [before, after] = [&triangles, &image].map(covered);
    let moved = |p: &&[u32; 16]| {
        let [x, y] = [1, 2].map(|k| f32::from_bits(p[k]));
        (x - SHIFT).abs() < 1e-3 && y.abs() < 1e-3
    };
    let moving = image.iter().filter(|p| p[0] != 0).filter(moved).count();
    ensure!(
        before > 3000 && after > before / 2 && moving == after,
        "{moving} of {after} pixels moved, after {before} pixels of triangles"
    );

    // Voxels keep the color of the triangles.
    let shift = (SHIFT * SIDE as f32) as usize;
    for (a, b) in triangles.iter().zip(&settled[shift..]) {
        if a[0] == 0 || b[0] == 0 {
            continue;
        }
        let bytes = a[8].to_le_bytes().into_iter().zip(b[8].to_le_bytes());
        ensure!(
            bytes.take(3).all(|(a, b)| a.abs_diff(b) <= 2),
            "voxels have the color {:x} instead of {:x}",
            b[8],
            a[8]
        );
    }
    check.app.world_mut().despawn(entity);
    check.app.update();
    println!("Voxels know their motion in the first frame, and keep their color.");
    Ok(())
}

/// A camera without the images that models draw to must skip them, and recover afterwards.
fn prepass(check: &mut Check) -> Result<()> {
    let asset = veil(check)?;
    check.look(&shots()[0]);
    let entity = spawn(check.app.world_mut(), &asset, default(), 73);
    let expected = still(check)?;
    ensure!(expected.iter().any(|p| p[0] != 0), "nothing was drawn");
    Errors::take();
    let camera = check.camera;
    let world = check.app.world_mut();
    world.entity_mut(camera).remove::<NormalPrepass>();
    for _ in 0..3 {
        check.app.update();
    }
    ensure!(check.stats().draws == 0, "models were drawn");
    let errors = Errors::take();
    ensure!(errors.is_empty(), "{errors:?}");
    let world = check.app.world_mut();
    world.entity_mut(camera).insert(NormalPrepass);
    ensure!(still(check)? == expected, "the image changed");
    check.app.world_mut().despawn(entity);
    check.app.update();
    println!("Cameras without a normal prepass skip models.");
    Ok(())
}
