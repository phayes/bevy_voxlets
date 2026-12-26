//! Draws a forest with plain wgpu, and saves the image. The guide "Build your own renderer" in
//! `docs/renderer.md` explains it.
//!
//! ```sh
//! cargo run --release -p lodlets_wgpu --example lodlets_renderer -- forest.png
//! cargo run --release -p lodlets_wgpu --example lodlets_renderer -- forest.png pine.lodlets
//! ```
//!
//! Without a model from `lodlets bake`, it makes a tree and bakes that. Add `--paint` to see
//! meshlets in orange, voxels in blue and far meshes in pink.
mod app;
mod screen;
mod tree;

use anyhow::{Context, Result};
use app::{App, SWAY, Scene, programs, settings};
use glam::{
    DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};
use lodlets::{ModelFile, ViewQuality, ranges::FileRanges};
use lodlets_wgpu::draw::{Camera, FrameSettings, HandoffMode, Source};
use std::sync::Arc;
use wgpu as w;

const SIZE: UVec2 = UVec2::new(1280, 720);

fn main() -> Result<()> {
    let (paint, files): (Vec<_>, Vec<_>) = std::env::args().skip(1).partition(|a| a == "--paint");
    let path = files.first().cloned().unwrap_or("forest.png".into());
    let (device, queue) = pollster::block_on(open())?;
    let source = match files.get(1) {
        // This leaves the finer voxels in the file until they are needed.
        Some(model) => {
            let file = Arc::new(FileRanges::open(model)?);
            Source::File(pollster::block_on(ModelFile::open(file))?)
        }
        None => tree::bake((&device, &queue))?,
    };
    let build_far = source
        .layout()
        .parts
        .iter()
        .any(|part| part.policy.far && part.policy.lod.own.voxlets());
    let mut app = App::new((&device, &queue), programs(&device)?, &source, SIZE)?;

    // Depth must be reversed. wgpu uses the same clip space as Direct3D.
    let view = look_at_mat4(DVec3::new(0., 9., 14.), DVec3::new(0., 2., -8.), DVec3::Y);
    let shape = SIZE.x as f32 / SIZE.y as f32;
    let lens = perspective_infinite_reverse(0.8, shape, 0.1);
    let trees: Vec<_> = (0..40 * 40).map(place).collect();
    let scene = Scene {
        camera: Camera::new(view, lens, SIZE),
        sun: Vec3::new(0.5, 0.7, 0.35).normalize(),
        shadow_reach: 24.,
        shadow_center: DVec3::ZERO,
        trees: &trees,
        sway: SWAY,
        wind: 1.,
        time: 2.,
        mode: HandoffMode::Auto,
        settings: FrameSettings {
            paint: !paint.is_empty(),
            ..settings(ViewQuality {
                far_switch: 3.5,
                ..ViewQuality::HIGH
            })
        },
        far: build_far.then_some(0.4),
    };

    // Far meshes take several frames to make, and then replace single trees over several more.
    let (mut totals, mut done) = (None, 0);
    for frame in 0.. {
        let (next, far) = app.draw(&scene)?;
        totals = next.or(totals);
        let loaded = app.streamed.jobs == 0 && app.streamed.coarse_parts == 0;
        let still = loaded && (!build_far || far.ready > 0) && far.waiting == 0;
        done = if still { done + 1 } else { 0 };
        if done == 64 || frame == 5000 {
            println!("{} trees after {frame} frames", trees.len());
            println!("{:?}\n{far:?}", totals.context("the GPU reported nothing")?);
            println!(
                "{} list bytes, {} voxel bytes, {} bytes uploaded in the final frame",
                app.renderer.list_bytes(),
                app.loader.voxel_bytes(),
                app.counts.uploaded
            );
            break;
        }
    }
    save(&device, &queue, &app.screen.image, &path)?;
    println!("saved {path}");
    Ok(())
}

/// Places trees in rows that go away from the camera, each one turned differently.
fn place(i: u32) -> Mat4 {
    let turn = 2.399963 * i as f32;
    let (x, z) = ((i % 40) as f32 - 19.5, (i / 40) as f32);
    let shift = 0.8 * Vec3::new(turn.sin(), 0., turn.cos());
    let place = Vec3::new(4.5 * x, 0., -4.5 * z) + shift;
    Mat4::from_translation(place) * Mat4::from_rotation_y(turn)
}

async fn open() -> Result<(w::Device, w::Queue)> {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None).await?;
    println!("{}", adapter.get_info().name);
    // The defaults are enough apart from the size of buffers. The features only save time.
    let most = adapter.limits();
    let faster = w::Features::DEPTH_CLIP_CONTROL | w::Features::SHADER_EARLY_DEPTH_TEST;
    let options = w::DeviceDescriptor {
        required_features: adapter.features() & faster,
        required_limits: w::Limits {
            max_buffer_size: most.max_buffer_size,
            max_storage_buffer_binding_size: most.max_storage_buffer_binding_size,
            ..Default::default()
        },
        ..Default::default()
    };
    Ok(adapter.request_device(&options).await?)
}

/// Copies a texture from the GPU into a PNG file.
fn save(device: &w::Device, queue: &w::Queue, texture: &w::Texture, path: &str) -> Result<()> {
    // Rows in the buffer must start at multiples of 256 bytes.
    let (width, height) = (texture.width(), texture.height());
    let row = (4 * width).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: u64::from(row * height),
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let layout = w::TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: Some(row),
        rows_per_image: None,
    };
    let target = w::TexelCopyBufferInfo {
        buffer: &buffer,
        layout,
    };
    encoder.copy_texture_to_buffer(texture.as_image_copy(), target, texture.size());
    queue.submit([encoder.finish()]);

    // Wait for the copy, then drop the unused end of each row.
    buffer.map_async(w::MapMode::Read, .., |result| {
        result.expect("read the image")
    });
    device.poll(w::PollType::wait_indefinitely())?;
    let bytes = buffer.get_mapped_range(..)?;
    let rows = bytes.chunks(row as usize);
    let pixels = rows.flat_map(|r| &r[..4 * width as usize]).copied();
    image::RgbaImage::from_raw(width, height, pixels.collect())
        .context("the image has the wrong size")?
        .save(path)?;
    Ok(())
}
