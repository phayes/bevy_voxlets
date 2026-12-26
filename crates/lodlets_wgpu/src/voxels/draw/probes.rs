//! Exercise the published, application-bound walk and the actual decision kernel.
use super::*;
use crate::{
    buffer::Row,
    readback::{Readback, wait_for},
    voxels::{
        Level, Voxels as Data,
        encoding::{Encoding, Profile},
    },
};
use wgpu::util::DeviceExt;

fn open() -> (w::Device, w::Queue) {
    let instance = w::Instance::new(w::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(w::util::initialize_adapter_from_env_or_default(
        &instance, None,
    ))
    .unwrap();
    pollster::block_on(adapter.request_device(&Default::default())).unwrap()
}

fn compute_words(
    device: &w::Device,
    queue: &w::Queue,
    source: &str,
    entry: &str,
    inputs: &[(u32, U, &[u8])],
    output: (u32, &[u32]),
    count: u32,
) -> Vec<u32> {
    let shader = device.create_shader_module(w::ShaderModuleDescriptor {
        label: None,
        source: w::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |contents, usage| {
        device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let result = buffer(bytemuck::cast_slice(output.1), U::STORAGE | U::COPY_SRC);
    let buffers: Vec<_> = inputs
        .iter()
        .map(|&(k, u, data)| (k, buffer(data, u)))
        .collect();
    let mut entries: Vec<_> = buffers.iter().map(|(k, b)| whole(&(*k, b))).collect();
    entries.push(whole(&(output.0, &result)));
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut commands = device.create_command_encoder(&Default::default());
    {
        let mut pass = commands.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        dispatch(&mut pass, count);
    }
    let copy = Readback::record(device, &mut commands, &result);
    wait_for(device, &queue.submit([commands.finish()]).unwrap()).unwrap();
    copy.wait().unwrap()
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn handoff_covers_partial_workgroups_and_uses_authored_spacing() {
    let (device, queue) = open();
    let object = Row::new(Mat4::IDENTITY, Mat4::IDENTITY, [0; 2], 1);
    let levels = [1., 2.].map(|edge| LevelRow {
        edge,
        ..LevelRow::zeroed()
    });
    for count in [1u32, 63, 64, 65] {
        let eye = EyeRow {
            clip_from_world: Mat4::IDENTITY,
            viewport: Vec4::new(0., 0., 2., 2.),
            voxel_switch: 1.,
            count,
            ..EyeRow::zeroed()
        };
        // Alternate fine and coarse availability. Leave guard words on both sides.
        let parts: Vec<_> = (0..count)
            .map(|i| PartRow {
                levels: 2,
                switch_size: 1.,
                loaded: i % 2,
                ..PartRow::zeroed()
            })
            .collect();
        let sights: Vec<_> = (0..count)
            .map(|i| Sight {
                first_part: i,
                first_share: i + 1,
                parts: 1,
                ..Default::default()
            })
            .collect();
        let n = count as usize;
        let words = compute_words(
            &device,
            &queue,
            crate::SHARE,
            "decide",
            &[
                (0, U::UNIFORM, bytemuck::bytes_of(&eye)),
                (1, U::STORAGE, bytemuck::bytes_of(&object)),
                (2, U::STORAGE, bytemuck::cast_slice(&parts)),
                (3, U::STORAGE, bytemuck::cast_slice(&levels)),
                (4, U::STORAGE, bytemuck::cast_slice(&sights)),
            ],
            (5, &vec![UNDECIDED; n + 2]),
            count,
        );
        assert_eq!(words[0], UNDECIDED);
        assert_eq!(words[n + 1], UNDECIDED);
        assert!(words[1..=n].iter().all(|&v| v == 32768), "{words:?}");
    }
}

#[test]
#[ignore = "uses a native wgpu adapter"]
fn trace_finds_cells_at_nonzero_offsets() {
    let (device, queue) = open();
    let mut resolver =
        wesl::resolver::StandardResolver::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/custom"));
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    let source = wesl::Compiler::new(Default::default())
        .with_resolver(resolver)
        .compile_module(&"package::trace".parse().unwrap())
        .unwrap()
        .to_string();
    let grid = Grid {
        lower: Vec3::ZERO,
        edge: 1.,
        dims: UVec3::splat(4),
    };
    let level = Level::pack(
        grid,
        Fit::Scalar,
        [(0, [0, 0x3c00, 0x3c000000, 0x3c000000, 80f32.to_bits(), 0])],
    )
    .unwrap();
    let data = Data::new([0; 16], vec![level]).unwrap();
    let profile = Profile::new(&data);
    for compact in [false, true] {
        let level = &data.levels()[0];
        let plan = profile.plan(
            level,
            if compact {
                Encoding::Compact
            } else {
                Encoding::Original
            },
        );
        let mut packed = vec![u32::from(compact); 7];
        packed.extend_from_slice(&plan.encode(level));
        let hits = compute_words(
            &device,
            &queue,
            &source,
            "probe",
            &[(5, U::STORAGE, bytemuck::cast_slice(&packed))],
            (6, &[0, 0]),
            1,
        );
        assert!((7..packed.len() as u32).contains(&hits[0]), "{hits:?}");
        assert_eq!(hits[1], u32::MAX);
    }
}
