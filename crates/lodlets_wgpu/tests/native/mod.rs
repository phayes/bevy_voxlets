//! Shared by the tests that need a GPU.
use lodlets_wgpu::bake::GpuBaker;
use wgpu as w;

pub fn open() -> (w::Device, w::Queue) {
    let options = w::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = w::Instance::new(options);
    let adapter = w::util::initialize_adapter_from_env_or_default(&instance, None);
    let adapter = pollster::block_on(adapter).unwrap();
    eprintln!("{:?}", adapter.get_info());
    let options = GpuBaker::device_options(&adapter, false);
    pollster::block_on(adapter.request_device(&options)).unwrap()
}

/// Copies the pixels of a texture with four bytes each to the CPU.
pub fn read(device: &w::Device, queue: &w::Queue, texture: &w::Texture) -> Vec<[u8; 4]> {
    let row = 4 * texture.width();
    assert!(row.is_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT));
    let buffer = device.create_buffer(&w::BufferDescriptor {
        label: None,
        size: u64::from(row * texture.height()),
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
    buffer.map_async(w::MapMode::Read, .., |result| result.unwrap());
    device.poll(w::PollType::wait_indefinitely()).unwrap();
    let bytes = buffer.get_mapped_range(..).unwrap();
    bytes.as_chunks::<4>().0.to_vec()
}
