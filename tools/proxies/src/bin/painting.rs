//! Untimed image and opacity checks. See docs/projection-study.md.
//! Run from tools/proxies to keep the generated frames out of version control.
use anyhow::{Result, ensure};
use glam::{Mat3, Mat4, UVec3, Vec3, Vec4};
use std::fs;
use voxlets_core::Voxels;
use voxlets_proxies::{Mesh, Quality, Renderer, Resident, Stage, Target, Tile, View};
use wgpu::{self as w, util::DeviceExt};
fn control() -> bool {
    std::env::args().any(|a| a == "control")
}

fn dense() -> bool {
    std::env::args().any(|a| a == "dense")
}
const FRAMES: usize = 6;
const COLOR: w::TextureFormat = w::TextureFormat::Rgba8Unorm;
const DEPTH: w::TextureFormat = w::TextureFormat::Depth32Float;
const N: u32 = 4;
const SCENE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bakes/ridge");
const TILE: Vec3 = Vec3::new(52., 32., 24.);
const SLOTS: UVec3 = UVec3::new(80, 48, 36);
fn save(path: &str, wi: u32, he: u32, rgb: &[u8]) -> Result<()> {
    let mut f = png::Encoder::new(std::io::BufWriter::new(fs::File::create(path)?), wi, he);
    f.set_color(png::ColorType::Rgb);
    f.set_depth(png::BitDepth::Eight);
    f.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut file = f.write_header()?;
    file.write_image_data(rgb)?;
    Ok(())
}
#[expect(
    clippy::approx_constant,
    reason = "preserve the original placement sequence including its rounded rotation range"
)]
fn grove() -> Vec<(usize, Mat4)> {
    let mut rand = 0xbdee7319u32;
    let mut next = || {
        rand ^= rand << 13;
        rand ^= rand >> 17;
        rand ^= rand << 5;
        (rand >> 8) as f32 / 16777216.
    };
    let mut trees = vec![];
    // Three informal groups, with a path running between them.
    let (rows, cols) = if dense() {
        (10u32, 18u32)
    } else {
        (6u32, 11u32)
    };
    for j in 0..rows {
        for i in 0..cols {
            let x = 4. + (if dense() { 2.58 } else { 4.38 }) * i as f32 + (next() - 0.5) * 2.2;
            let z = 4.4 + (if dense() { 2.54 } else { 4.54 }) * j as f32 + (next() - 0.5) * 2.6;
            if dense() {
                if (x - 23. - (z - 16.) * 0.36).abs() < 1.8
                    || (x > 38. && z > 22. && next() < 0.60)
                    || next() < 0.08
                {
                    continue;
                }
            } else if (x - 23. - (z - 16.) * 0.28).abs() < 3.15
                || (x > 35. && z > 23.)
                || next() < 0.16
            {
                continue;
            }
            let pine = next() < if x > 30. { 0.68 } else { 0.33 };
            let s = 0.62 + next() * 0.39;
            let size = Vec3::new(
                s * (0.95 + next() * 0.29),
                s * (0.96 + next() * 0.14),
                s * (0.92 + next() * 0.28),
            );
            let model = Mat4::from_translation(Vec3::new(x, 0., z))
                * Mat4::from_rotation_y(next() * 6.283)
                * Mat4::from_scale(size);
            trees.push((pine as usize, model));
        }
    }
    trees
}
fn inputs(d: &w::Device) -> Result<([w::Buffer; 3], u32)> {
    let mut data = vec![];
    if !control() {
        for name in [
            "linden-2924769641b2a669.voxlets",
            "pine-9dcab4a0e2271265.voxlets",
        ] {
            data.push(Voxels::decode(&fs::read(format!("{SCENE}/{name}"))?)?);
        }
    }
    let trees = if control() {
        use voxlets_core::{Fit, Grid, Level};
        let g = Grid {
            lower: Vec3::ZERO,
            edge: 1.,
            dims: UVec3::new(80, 36, 48),
        };
        let level = Level::pack(
            g,
            Fit::Scalar,
            (0..g.cells()).filter_map(|i| {
                let [x, y, z] = g.coords(i).to_array();
                let solid = (3..23).contains(&x) && (4..25).contains(&y) && (16..32).contains(&z);
                let sheet = (29..49).contains(&x) && (4..25).contains(&y) && z == 26;
                let grate =
                    (55..76).contains(&x) && (4..25).contains(&y) && z == 22 && (x - 55) % 4 < 2;
                if !solid && !sheet && !grate {
                    return None;
                }
                Some((
                    i,
                    [0x418d89, 0x3c00, 0x3c000000, 0x3c000000, 32f32.to_bits(), 0],
                ))
            }),
        )?;
        data = vec![Voxels::exact([0u8; 16], vec![level])?];
        vec![(
            0,
            Mat4::from_scale_rotation_translation(
                Vec3::new(0.65, 2. / 3., 2. / 3.),
                glam::Quat::IDENTITY,
                Vec3::new(0., -0.5, 0.),
            ),
        )]
    } else {
        grove()
    };
    let n = trees.len() as u32;
    let mut rows = vec![0u32; 64 * trees.len()];
    let mut blocks = vec![];
    let mut levels = vec![0u32; trees.len() * 2];
    for vox in &data {
        let field = vox.levels().last().unwrap();
        levels.extend([blocks.len() as u32, 0]);
        blocks.extend_from_slice(field.words());
    }
    for (i, (kind, m)) in trees.iter().enumerate() {
        let field = data[*kind].levels().last().unwrap();
        let grid = field.grid();
        let j = n + *kind as u32;
        let row = &mut rows[i * 64..(i + 1) * 64];
        row[..16].copy_from_slice(&m.to_cols_array().map(f32::to_bits));
        row[16..32].copy_from_slice(&m.inverse().to_cols_array().map(f32::to_bits));
        row[52..55].copy_from_slice(&grid.lower.to_array().map(f32::to_bits));
        row[55] = grid.edge.to_bits();
        row[56..59].copy_from_slice(&grid.dims.to_array());
        row[59] = field.fit() as u32;
        row[60] = 41 + i as u32 * 31337;
        row[62] = levels[2 * j as usize];
        levels[2 * i] = j;
        levels[2 * i + 1] = 1;
    }
    let upload = |w: &[u32]| {
        d.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(w),
            usage: w::BufferUsages::STORAGE,
        })
    };
    if control() {
        println!("Box, sheet and slotted grating");
    } else {
        println!(
            "Grove: {} linden / {} pine",
            trees.iter().filter(|t| t.0 == 0).count(),
            trees.iter().filter(|t| t.0 == 1).count()
        );
    }
    Ok(([upload(&rows), upload(&blocks), upload(&levels)], n))
}
#[allow(non_snake_case, deprecated)]
fn view(angle: f32, phase: u32, far: bool, pan: f32) -> View {
    let (W, H) = if far { (128, 80) } else { (832, 480) };
    let t = angle.to_radians();
    let a = if angle > 89. {
        0f32
    } else if angle == 35. {
        0.73f32
    } else if angle == 48. {
        -0.93f32
    } else if angle == 23. {
        1.22f32
    } else if angle == 51. {
        -2.08f32
    } else {
        0.110f32
    };
    let to_eye = Vec3::new(a.sin() * t.cos(), t.sin(), a.cos() * t.cos());
    let at = Vec3::new(26., 9.80, 16.) + Vec3::new(a.cos(), 0., -a.sin()) * (pan / 0.6);
    let half = if far {
        0.5 * W as f32 / 0.6
    } else if [23., 35., 48., 51.].contains(&angle) {
        41.
    } else if angle > 40. && angle < 85. {
        32.3
    } else if angle > 85. {
        28.8
    } else {
        27.0
    };
    let h = half * H as f32 / W as f32;
    let clip = glam::camera::rh::proj::directx::orthographic(-half, half, -h, h, 0.1, 200.)
        * glam::camera::rh::view::look_at_mat4(
            at + to_eye * 100.,
            at,
            if angle > 89. { -Vec3::Z } else { Vec3::Y },
        );
    View {
        clip_from_world: clip,
        viewport: Vec4::new(0., 0., W as f32, H as f32),
        toward_sun: Vec3::new(-0.72, 1., 0.42).normalize(),
        ambient: 0.38,
        phase,
        pixel_shift: 0,
    }
}
use voxlets_proxies::capture::{Capture, Frame, Reference};
fn render(
    scene: &Capture<'_>,
    mesh: &Mesh,
    label: &str,
    name: &str,
    angle: f32,
    far: bool,
    pan: f32,
) -> Result<()> {
    let mut v = view(angle, 0, far, pan);
    if name.ends_with("relit") {
        v.toward_sun = Vec3::new(0.93, 0.26, -0.5).normalize();
        v.ambient = 0.16;
    }
    let meshes = if label == "ref" {
        &[][..]
    } else {
        std::slice::from_ref(mesh)
    };
    let Frame {
        rgb,
        coverage,
        moment,
    } = scene.render(meshes, v, if far { 12 } else { FRAMES }, 199.9)?;
    fs::write(format!("frames/{name}-{label}.alpha"), coverage)?;
    fs::write(
        format!("frames/{name}-{label}.mom"),
        bytemuck::cast_slice(&moment),
    )?;
    save(
        &format!("frames/{name}-{label}.png"),
        v.viewport.z as u32,
        v.viewport.w as u32,
        &rgb,
    )?;
    fs::write(format!("frames/{name}-{label}.rgb"), &rgb)?;
    Ok(())
}

fn main() -> Result<()> {
    fs::create_dir_all("frames")?;
    let inst = w::Instance::new(w::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(inst.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    println!("GPU {}", adapter.get_info().name);
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))?;
    let ([ins, blocks, levels], count) = inputs(&d)?;
    let reference = Reference::new(&d, &ins, &blocks, count, false);
    let resident = Resident {
        instances: &ins,
        blocks: &blocks,
        levels: &levels,
    };
    let target = Target {
        color: COLOR,
        depth: DEPTH,
        reverse_z: false,
        samples: N,
    };
    let r = Renderer::new(&d, target, false, view(12., 0, false, 0.))?;
    let world = Mat4::from_mat3_translation(
        Mat3::from_cols(Vec3::X, Vec3::Z, Vec3::Y),
        Vec3::new(0., -0.5, 0.),
    );

    let scene = if dense() {
        "dense-"
    } else if control() {
        "test-"
    } else {
        ""
    };
    let short = std::env::args().any(|a| a == "check");

    let tile = Tile {
        world_from_tile: world,
        extent: TILE,
        cells: SLOTS,
        first: 0,
        count,
        seed: 779,
        fade: 0xffff0000,
    };
    use voxlets_proxies::paint::{Fit, Painter, Settings, Source};
    let painter = Painter::new(&d, false);
    let args = |arg: &str| std::env::args().any(|a| a == arg);
    let scene = format!("{}{}", if args("fine") { "fine-" } else { "" }, scene);
    let settings = Settings {
        spacing: if args("fine") { 1. / 3. } else { 0.5 },
        ..Default::default()
    };
    let scene_camera = Capture {
        d: &d,
        q: &q,
        renderer: &r,
        reference: &reference,
    };
    let capture = |mesh: &Mesh, label: &str| -> Result<()> {
        if args("audit") {
            return Ok(());
        }
        for (eye, angle, pan) in [
            ("top", 90., 0.),
            ("low", 7., 0.),
            ("high", 63., 0.),
            ("mid", 35., 0.),
            ("side", 48., 0.),
            ("left", 23., 0.),
            ("back", 51., 0.),
            ("relit", 23., 0.),
            ("step1", 35., 0.25),
            ("step2", 35., 0.5),
            ("step3", 35., 0.75),
            ("step4", 35., 1.),
        ] {
            if (short || label == "z" || label == "zonly") && eye != "top" {
                continue;
            }
            if pan > 0. && control() {
                continue;
            }
            for far in [true, false] {
                if !far
                    && (short
                        || (args("fine") && args("solo"))
                        || pan > 0.
                        || !["top", "low", "high", "left"].contains(&eye))
                {
                    continue;
                }
                let name = format!("{scene}{}{eye}", if far { "far-" } else { "" });
                render(&scene_camera, mesh, label, &name, angle, far, pan)?;
            }
        }
        Ok(())
    };
    let solo = args("solo");
    for side in [2, 1] {
        if side == 1 && (short || args("audit")) {
            continue;
        }
        let quality = Quality {
            chart_side: side,
            bin_capacity: 32,
            quad_budget: 65535,
            threshold: 0.012,
            pixels_per_unit: 0.6,
            max_patch_error: 0.04,
        };
        let mesh = if solo {
            None
        } else {
            let mut job = r.start_inward(&d, resident, tile, quality)?;
            let mut e = d.create_command_encoder(&Default::default());
            while job.stage() != Stage::Nets {
                job.advance(&mut e);
            }
            q.submit([e.finish()]);
            let mesh = job.finish();
            if side == 2 {
                capture(&mesh, "ref")?;
            }
            capture(&mesh, &format!("direct{side}"))?;
            Some(mesh)
        };
        for source in [Source::Trace, Source::Cells, Source::Bricks] {
            if side == 1 && source != Source::Trace && !solo {
                continue;
            }
            let mut paint = if let Some(mesh) = mesh.as_ref() {
                painter.start(&d, &r, mesh, resident, source, settings)?
            } else {
                let mut e = d.create_command_encoder(&Default::default());
                let p =
                    painter.unpainted(&d, &r, &mut e, tile, quality, resident, source, settings)?;
                q.submit([e.finish()]);
                p
            };
            let mut retained = vec![];
            for view in 1..=7 {
                let mut e = d.create_command_encoder(&Default::default());
                paint.advance(&mut e)?;
                if side == 2 {
                    let buf = paint.audit(&mut e)?;
                    retained.push(readback(&d, &mut e, &buf));
                }
                let mut shots = vec![];
                let mut shot = |label: &str, fit, prior| -> Result<()> {
                    shots.push((label.to_string(), paint.snapshot(&mut e, fit, prior)?));
                    Ok(())
                };
                if solo && view == 7 {
                    let method = match source {
                        Source::Trace => "ray",
                        Source::Queue => "queue",
                        Source::Cells => "splat",
                        Source::Bricks => "brick",
                    };
                    shot(&format!("{method}{side}"), Fit::Quadratic, false)?;
                } else if !solo {
                    match (source, view) {
                        (Source::Trace, 1) if side == 2 => {
                            shot("z", Fit::Axes, true)?;
                            shot("zonly", Fit::Axes, false)?;
                        }
                        (Source::Trace, 3) => {
                            shot(&format!("three{side}"), Fit::Axes, true)?;
                            shot(&format!("trio{side}"), Fit::Axes, false)?;
                        }
                        (Source::Trace, 7) => {
                            shot(&format!("seven{side}"), Fit::Axes, true)?;
                            shot(&format!("full{side}"), Fit::Quadratic, true)?;
                            shot(&format!("pure{side}"), Fit::Axes, false)?;
                            shot(&format!("quad{side}"), Fit::Quadratic, false)?;
                        }
                        (Source::Cells, 7) => {
                            shot("cells", Fit::Axes, false)?;
                            shot("cells_prior", Fit::Axes, true)?;
                        }
                        (Source::Bricks, 7) => shot("bricks", Fit::Axes, false)?,
                        _ => (),
                    }
                }
                q.submit([e.finish()]);
                for (label, painted) in shots {
                    capture(&painted, &label)?;
                }
            }
            let mut e = d.create_command_encoder(&Default::default());
            let stats = readback(&d, &mut e, paint.counters());
            q.submit([e.finish()]);
            let values = download(&d, &stats)?;
            let v: &[u32] = bytemuck::cast_slice(&values);
            let texels = v[4] * side * side;
            println!(
                "{scene}{source:?} side={side} faces={} cells={} overflow={} numeric={} scratch={}",
                v[4], v[1], v[5], v[6], paint.scratch
            );
            ensure!(v[4] > 0 && v[4] <= 65535, "invalid net");
            for (i, buf) in retained.iter().enumerate() {
                let values = download(&d, buf)?;
                let pixels: &[[f32; 4]] = bytemuck::cast_slice(&values);
                let mut total = [0f64; 4];
                for a in pixels {
                    ensure!(a.iter().all(|f| f.is_finite()), "invalid source");
                    for j in 0..3 {
                        total[j] += a[j] as f64;
                    }
                    total[3] = total[3].max(a[3] as f64);
                }
                let t = &v[8 * (1 + i)..8 * (2 + i)];
                println!(
                    "view={i} n={} touched={} overflow={} ambiguous={} spans={} bins={} missed={} zero={} unseen={}/{} unassigned={:.4}% MAE={:.8} peak={:.7}",
                    pixels.len(),
                    t[0],
                    t[1],
                    t[2],
                    t[3],
                    t[4],
                    t[5],
                    t[6],
                    t[7],
                    texels,
                    100. * (1. - total[1] / total[0].max(1e-10)),
                    total[2] / f64::from(t[3].max(1)),
                    total[3]
                );
                ensure!(t[0] == 0 || t[3] > 0, "no valid surface crossings");
                ensure!(
                    total[3] < 0.001,
                    "interval opacity differs by more than 0.001"
                );
            }
        }
    }
    Ok(())
}
fn readback(d: &w::Device, e: &mut w::CommandEncoder, src: &w::Buffer) -> w::Buffer {
    let b = d.create_buffer(&w::BufferDescriptor {
        label: Some("diagnostics"),
        size: src.size(),
        usage: w::BufferUsages::MAP_READ | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    e.copy_buffer_to_buffer(src, 0, &b, 0, src.size());
    b
}
fn download(d: &w::Device, b: &w::Buffer) -> Result<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::channel();
    b.slice(..)
        .map_async(w::MapMode::Read, move |x| tx.send(x).unwrap());
    d.poll(w::PollType::wait_indefinitely())?;
    rx.recv()??;
    Ok(b.slice(..).get_mapped_range()?.to_vec())
}
