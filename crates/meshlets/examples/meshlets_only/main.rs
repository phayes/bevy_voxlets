//! Draws a field of knots as meshlets with plain wgpu, and saves the image.
//!
//! Run `cargo run --release -p meshlets --example meshlets_only -- knots.png`.
mod app;

use anyhow::{Context, Result};
use app::{App, copies, program};
use glam::{
    DVec3, Mat4, UVec2, Vec3, camera::rh::proj::directx::perspective_infinite_reverse,
    dcamera::rh::view::look_at_mat4,
};
use meshlets::renderer::{Camera, Settings};
use wgpu as w;

const SIZE: UVec2 = UVec2::new(1280, 720);

fn main() -> Result<()> {
    let path = std::env::args().nth(1).unwrap_or("knots.png".into());
    let (device, queue) = pollster::block_on(open())?;
    let mut app = App::new((&device, &queue), program()?, SIZE)?;

    // Depth must be reversed. wgpu uses the same clip space as Direct3D.
    let view = look_at_mat4(DVec3::new(0., 4., 6.), DVec3::new(0., 0., -4.), DVec3::Y);
    let shape = SIZE.x as f32 / SIZE.y as f32;
    let lens = perspective_infinite_reverse(0.8, shape, 0.1);
    let camera = Camera::new(view, lens, SIZE);
    let places = (0..64 * 64).map(|i| {
        let (x, z) = (i % 64 - 32, -(i / 64));
        Mat4::from_translation(2.5 * Vec3::new(x as f32, 0., z as f32))
    });
    let places: Vec<_> = places.collect();
    let (knots, triangles) = (places.len(), app.mesh.triangles);
    println!("{knots} knots with {triangles} triangles each");

    let totals = app.draw(camera, &copies(&places), &Settings::default())?;
    println!("drew {} meshlets", totals.drawn[0]);
    save(&device, &queue, &app.screen.color, &path)?;
    println!("saved {path}");
    Ok(())
}

async fn open() -> Result<(w::Device, w::Queue)> {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None).await?;
    println!("{}", adapter.get_info().name);
    // The defaults are enough for this scene. Larger ones need larger buffers.
    let most = adapter.limits();
    let options = w::DeviceDescriptor {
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
