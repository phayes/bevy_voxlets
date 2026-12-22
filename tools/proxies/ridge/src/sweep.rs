//! Untimed, tree-only diagnostic. Orthographic cameras give all groups
//! the same footprint, including the front and back of a grazing view.
use crate::{
    Source,
    bake::{self, Baker, Recipe},
    ridge::{Survey, survey::CENTRE},
};
use anyhow::{Context, Result, ensure};
use bevy::{
    prelude::*,
    render::renderer::{RenderDevice, RenderQueue},
};
use std::{fs, io::Write, path::Path};
use voxlets_proxies::{Mesh, View, capture::Capture};

const WIDTH: u32 = 320;
const HEIGHT: u32 = 256;
const SCALE: f32 = 0.6;
const SPAN: f32 = 640.;
pub const CASES: [(&str, f32, u32); 5] = [
    ("control", bake::PITCH, 1),
    ("moderate", 1.5, 2),
    ("two", 2., 2),
    ("detail", 2., 3),
    ("coarse", 3., 3),
];

#[allow(deprecated)]
fn view(angle: f32, azimuth: f32, pan: f32, relit: bool) -> View {
    let pose = Survey::new(SCALE, angle, azimuth).unwrap().pose(900.);
    let centre = CENTRE + *pose.right() * (pan / SCALE);
    let eye = Transform::from_translation(centre - *pose.forward() * (1. + 0.5 * SPAN))
        .with_rotation(pose.rotation);
    let w = WIDTH as f32 * 0.5 / SCALE;
    let h = HEIGHT as f32 * 0.5 / SCALE;
    let clip = Mat4::orthographic_rh(-w, w, -h, h, 1., 1. + SPAN) * eye.to_matrix().inverse();
    let sun = if relit {
        Vec3::new(-0.89, 0.26, -0.44)
    } else {
        Vec3::new(0.63, 0.78, 0.41)
    };
    View {
        clip_from_world: clip,
        viewport: Vec4::new(0., 0., WIDTH as f32, HEIGHT as f32),
        toward_sun: sun.normalize(),
        ambient: if relit { 0.16 } else { 0.38 },
        phase: 0,
        pixel_shift: 0,
    }
}

// Test one optional way of describing the 2 m recipe. Its screen
// targets stay fixed for the whole traversal of a band, independent
// of viewer zoom. The viewer also accepts explicit grid and chart sizes.
fn projected_recipe(ppu: f32) -> Recipe {
    let (support, texel, projection) = (1.2f32, 0.6f32, 0.3f32);
    Recipe {
        diagonal_spacing: None,
        views: 7,
        batch: 1,
        reuse: false,
        reserve: default(),

        pitch: support / ppu,
        side: (support / texel).ceil() as u32,
        spacing: projection / ppu,
        pixels_per_unit: ppu,
        bounds: None,
        count_jobs: false,
    }
}

fn pictures(dir: &Path, name: &str, cap: &Capture<'_>, meshes: &[Mesh], scale: f32) -> Result<()> {
    for (label, angle, azimuth, pan) in [
        ("oblique", 48., -53., 0.),
        ("low", 7., -53., 0.),
        ("top", 90., 0., 0.),
        ("relit", 48., -53., 0.),
        ("pan", 48., -53., 0.5),
        ("step", 48., -53., 1.),
    ] {
        let mut v = view(angle, azimuth, pan, label == "relit");
        // Scale the camera and clip planes uniformly. Depth remains
        // expressed in original ridge units for direct comparison.
        v.clip_from_world *= Mat4::from_scale(Vec3::splat(1. / scale));
        let result = cap.render(meshes, v, 8, SPAN)?;
        let path = dir.join(format!("{label}-{name}"));
        image::save_buffer(
            path.with_extension("png"),
            &result.rgb,
            WIDTH,
            HEIGHT,
            image::ColorType::Rgb8,
        )?;
        fs::write(path.with_extension("rgb"), &result.rgb)?;
        fs::write(
            path.with_extension("mom"),
            bytemuck::cast_slice(&result.moment),
        )?;
    }
    Ok(())
}

pub fn run(w: &mut World, source: Source, dir: &Path, study: bool) -> Result<()> {
    fs::create_dir_all(dir)?;
    let device = w.resource::<RenderDevice>().clone();
    let queue = w.resource::<RenderQueue>().clone();
    let d = device.wgpu_device();
    let q = &*queue;
    let mut log = fs::File::create(dir.join("nets.csv"))?;
    writeln!(
        log,
        "name,pitch,side,groups,triangles,texels,display_bytes,unpublished"
    )?;
    let mut faces_at_two = None;
    let cases = if study {
        bake::budgets()
    } else {
        CASES
            .into_iter()
            .chain([("scaled", 4., 2)])
            .map(|(name, pitch, side)| {
                let mut recipe = if name == "scaled" {
                    projected_recipe(SCALE / 2.)
                } else {
                    Recipe::new(pitch, side)?
                };
                recipe.bounds = bake::default_bounds(source);
                Ok((name, source, recipe))
            })
            .collect::<Result<Vec<_>>>()?
    };
    for (name, source, recipe) in cases {
        let scale = if name == "scaled" { 2. } else { 1. };
        let (pitch, side) = (recipe.pitch, recipe.side);
        let (baker, groups) = Baker::new(
            d,
            w,
            source,
            recipe,
            bake::TargetView::Diagnostic { scene_scale: scale },
        )?;
        let reference = baker.reference(d);
        let cap = Capture {
            d,
            q,
            renderer: &baker.renderer,
            reference: &reference,
        };
        if matches!(name, "control" | "original") {
            pictures(dir, "individual", &cap, &[], scale)?;
            println!("Captured individual fields at {SCALE} px/m");
        }
        let mut meshes = Vec::with_capacity(groups.len());
        let mut faces = 0;
        let mut bytes = 0;
        for g in &groups {
            let mut e = d.create_command_encoder(&default());
            let mesh = baker.encode(d, &mut e, g.tile)?;
            q.submit([e.finish()]);
            faces += Context::with_context(bake::check(d, q, &mesh), || {
                format!("{name} tile {}", g.tile.seed)
            })?;
            bytes += mesh.bytes.display;
            meshes.push(mesh);
        }
        if pitch == 2. {
            ensure!(
                *faces_at_two.get_or_insert(faces) == faces,
                "chart side changed the geometry"
            );
        }
        let triangles = faces * 2;
        println!("{name} · {triangles} triangles, {side}x{side} charts, all nets published");
        pictures(dir, name, &cap, &meshes, scale)?;
        if name == "scaled" {
            fs::write(
                dir.join("rescale.txt"),
                format!("scene_scale={scale}\ntriangles={triangles}\n"),
            )?;
            ensure!(
                faces_at_two == Some(faces),
                "rescaled geometry changed face count"
            );
            continue;
        }
        writeln!(
            log,
            "{name},{pitch},{side},{},{triangles},{},{bytes},0",
            groups.len(),
            faces * side * side
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_experiment_rescales_without_changing_the_chart() {
        for scale in [0.125, 1., 2., 32.] {
            let r = projected_recipe(SCALE / scale);
            assert_eq!(r.pitch, 2. * scale);
            assert_eq!(r.spacing, 0.5 * scale);
            assert_eq!(r.side, 2);
        }
    }
}
