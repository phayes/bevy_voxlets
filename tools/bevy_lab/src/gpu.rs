//! The lab plugin creates one compute pipeline on Bevy's RenderDevice.
//! Explicit readback and timestamp queries are confined to the experiment.
use anyhow::{Result, ensure};
use bevy_app::{App, Plugin, Startup};
use bevy_ecs::prelude::*;
use bevy_render::renderer::{RenderDevice, RenderQueue};
use bytemuck::{Pod, Zeroable};
use std::{sync::mpsc, time::Instant};
use wgpu::{BufferUsages as Usage, util::DeviceExt};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct Params {
    pub size: [u32; 4],
    pub image: [u32; 4],
    pub eye: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub dir: [f32; 4],
}

#[derive(Resource)]
pub struct ProbePipeline(wgpu::ComputePipeline);

pub struct VoxletsProbePlugin;
impl Plugin for VoxletsProbePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup);
    }
}

fn setup(mut commands: Commands, device: Res<RenderDevice>) {
    let d = device.wgpu_device();
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("voxlets probe"),
        source: wgpu::ShaderSource::Wgsl(include_str!("march.wgsl").into()),
    });
    let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("voxlets probe"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    commands.insert_resource(ProbePipeline(pipeline));
}

pub struct Measured {
    pub pixels: Vec<[f32; 4]>,
    pub timings_ms: Vec<f64>,
    pub upload_ms: f64,
}

fn read(d: &wgpu::Device, buf: &wgpu::Buffer) -> Result<Vec<u8>> {
    let (send, recv) = mpsc::channel();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |s| {
        let _ = send.send(s);
    });
    d.poll(wgpu::PollType::wait_indefinitely())?;
    recv.recv()??;
    let bytes = buf.slice(..).get_mapped_range()?.to_vec();
    buf.unmap();
    Ok(bytes)
}

impl ProbePipeline {
    pub fn measure(
        &self,
        device: &RenderDevice,
        queue: &RenderQueue,
        params: &Params,
        words: &[u32],
        runs: u32,
    ) -> Result<Measured> {
        let d = device.wgpu_device();
        let [width, height, ..] = params.image;
        let size = u64::from(width) * u64::from(height) * 16;
        let limit = d.limits().max_storage_buffer_binding_size;
        ensure!(
            size <= limit && size_of_val(words) as u64 <= limit,
            "probe exceeds device binding size"
        );
        let buffer = |label, size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let settings = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera"),
            contents: bytemuck::bytes_of(params),
            usage: Usage::UNIFORM,
        });
        let out = buffer("pixels", size, Usage::STORAGE | Usage::COPY_SRC);
        let readback = buffer("image readback", size, Usage::COPY_DST | Usage::MAP_READ);
        let source = buffer(
            "packed blocks",
            size_of_val(words) as u64,
            Usage::COPY_DST | Usage::STORAGE,
        );
        d.poll(wgpu::PollType::wait_indefinitely())?;
        let start = Instant::now();
        queue.write_buffer(&source, 0, bytemuck::cast_slice(words));
        queue.submit([]);
        d.poll(wgpu::PollType::wait_indefinitely())?;
        let upload_ms = start.elapsed().as_secs_f64() * 1000.;
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe inputs"),
            layout: &self.0.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: settings.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: source.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.as_entire_binding(),
                },
            ],
        });
        let timed = d.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let timers = timed.then(|| {
            let count = 2 * runs;
            let len = 8 * u64::from(count);
            let queries = d.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("probe timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count,
            });
            let resolve = buffer("timestamps", len, Usage::QUERY_RESOLVE | Usage::COPY_SRC);
            let cpu = buffer("timestamp readback", len, Usage::COPY_DST | Usage::MAP_READ);
            (queries, resolve, cpu)
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        for iteration in 0..runs + 5 {
            let stamps = iteration.checked_sub(5).and_then(|i| {
                timers
                    .as_ref()
                    .map(|(query_set, ..)| wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(2 * i),
                        end_of_pass_write_index: Some(2 * i + 1),
                    })
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("voxel visibility"),
                timestamp_writes: stamps,
            });
            pass.set_pipeline(&self.0);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, size);
        if let Some((queries, resolve, cpu)) = &timers {
            encoder.resolve_query_set(queries, 0..2 * runs, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, cpu, 0, cpu.size());
        }
        queue.submit([encoder.finish()]);
        let bytes = read(d, &readback)?;
        let pixels = bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|b| bytemuck::pod_read_unaligned::<[f32; 4]>(b))
            .collect();
        let mut timings_ms = vec![];
        if let Some((_, _, cpu)) = timers {
            let period = f64::from(queue.get_timestamp_period());
            for pair in read(d, &cpu)?.as_chunks::<16>().0 {
                let [a, b] = bytemuck::pod_read_unaligned::<[u64; 2]>(pair);
                if b > a {
                    timings_ms.push((b - a) as f64 * period * 1e-6);
                }
            }
        }
        Ok(Measured {
            pixels,
            timings_ms,
            upload_ms,
        })
    }
}
