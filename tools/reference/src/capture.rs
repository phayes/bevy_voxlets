//! Keep the unquantised measurements separate from the illustration.
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    process::Command,
};

use anyhow::{Context, Result, ensure};
use png::{BitDepth, ColorType, Encoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::film::{Camera, Frame, Grid};

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

pub fn manifest() -> Value {
    let binary = std::env::current_exe().and_then(fs::read).ok();
    json!({
        "schema": 1,
        "binary_sha256": binary.map(|bytes| format!("{:x}", Sha256::digest(bytes))),
        "repository_head": git(&["rev-parse", "HEAD"]),
        "dirty": git(&["status", "--porcelain"]).map(|s| !s.is_empty()),
        "device": format!("CPU {} {}", std::env::consts::ARCH, std::env::consts::OS),
        "sampling": "regular subpixel centres, top row first",
        "seed": null,
        "projection": "orthographic",
        "units": "metres",
    })
}

pub fn save_json(path: &Path, value: &Value) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    serde_json::to_writer_pretty(&mut file, value)?;
    writeln!(file)?;
    Ok(file.flush()?)
}

fn png(path: &Path, grid: Grid, colour: ColorType, depth: BitDepth, data: &[u8]) -> Result<()> {
    let file = BufWriter::new(File::create(path)?);
    let mut encoder = Encoder::new(file, grid.width, grid.height);
    encoder.set_color(colour);
    encoder.set_depth(depth);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(data)?;
    Ok(writer.finish()?)
}

/// Return the quantitative summary that belongs to these files.
pub fn save(path: &Path, camera: Camera, frame: &Frame) -> Result<Value> {
    fs::create_dir_all(path).with_context(|| format!("creating {}", path.display()))?;
    let mut sky = Vec::with_capacity(frame.pixels.len() * 2);
    let mut preview = Vec::with_capacity(frame.pixels.len() * 3);
    let mut raw = BufWriter::new(File::create(path.join("pixels.f32le"))?);
    for pixel in &frame.pixels {
        let c = pixel.coverage;
        let channels = c.channels();
        ensure!(
            channels.iter().all(|v| (0.0..=1.0).contains(v))
                && (channels.iter().sum::<f64>() - 1.0).abs() < 1e-10,
            "invalid coverage {c:?}"
        );
        for value in channels
            .into_iter()
            .chain([pixel.mean_hit_depth.unwrap_or(-1.0)])
        {
            raw.write_all(&(value as f32).to_le_bytes())?;
        }
        sky.extend(((c.sky * 65535.).round() as u16).to_be_bytes());
        // False colours match the two-voxel illustration. No lighting or tone mapping.
        for [s, f, r, w] in [
            [169., 35., 215., 96.],
            [214., 116., 144., 69.],
            [239., 81., 65., 43.],
        ] {
            preview.push((s * c.sky + f * c.foliage + r * c.rear + w * c.wood).round() as u8);
        }
    }
    raw.flush()?;
    png(
        &path.join("sky.png"),
        frame.grid,
        ColorType::Grayscale,
        BitDepth::Sixteen,
        &sky,
    )?;
    png(
        &path.join("preview.png"),
        frame.grid,
        ColorType::Rgb,
        BitDepth::Eight,
        &preview,
    )?;
    Ok(json!({
        "camera": camera,
        "grid": frame.grid,
        "rays": frame.grid.ray_count(),
        "mean": frame.mean(),
    }))
}

/// Side-by-side reference, estimate and signed error. Both inputs are fractions
/// evaluated before display quantisation. The last panel saturates at ±2 pp.
pub fn comparison(path: &Path, frame: &Frame, exact: &[f64]) -> Result<Value> {
    let w = frame.grid.width as usize;
    ensure!(exact.len() == frame.pixels.len(), "reference size mismatch");
    let mut image = vec![0; 9 * exact.len()];
    let (mut signed, mut absolute, mut worst) = (0., 0., 0_f64);
    let (mut squared, mut location) = (0., 0);
    for (i, (&target, p)) in exact.iter().zip(&frame.pixels).enumerate() {
        let observed = p.coverage.sky;
        let diff = 100. * (observed - target);
        signed += diff;
        absolute += diff.abs();
        squared += diff * diff;
        if diff.abs() > worst {
            worst = diff.abs();
            location = i;
        }
        let offset = (i / w * 3 * w + i % w) * 3;
        let intensity = (diff.abs() * 127.5).round() as u8;
        let heat = if diff > 0. {
            [intensity, 0, 0]
        } else {
            [0, 0, intensity]
        };
        image[offset..offset + 3].fill((255. * target).round() as u8);
        image[offset + 3 * w..offset + 3 * w + 3].fill((255. * observed).round() as u8);
        image[offset + 6 * w..offset + 6 * w + 3].copy_from_slice(&heat);
    }
    let mut grid = frame.grid;
    grid.width *= 3;
    png(
        &path.join("comparison.png"),
        grid,
        ColorType::Rgb,
        BitDepth::Eight,
        &image,
    )?;
    Ok(json!({
        "signed_pp": signed / exact.len() as f64,
        "mean_absolute_pp": absolute / exact.len() as f64,
        "max_absolute_pp": worst,
        "rms_pp":(squared/exact.len() as f64).sqrt(),
        "worst_pixel":{"x":location%w,"y":location/w,"reference_sky":exact[location],"candidate_sky":frame.pixels[location].coverage.sky},
    }))
}
