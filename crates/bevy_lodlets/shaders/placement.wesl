// Additional stage output for Bevy's prepass material shaders.
import lodlets::layout::drawing::{Batch, inverse_turn};
import nibe_gpu::encoding::texture_format::pack_rgb9e5ufloat;

// What the shaders of a material with its own pipelines read about one placement. The layout
// must match `Mesh` in Bevy's `mesh_types.wesl`.
public struct Row {
    // Rows of the transforms from mesh space to world space, now and in the last frame.
    world: mat3x4f,
    previous: mat3x4f,
    // The nine numbers of the inverse transpose, for turning normals.
    turn: mat2x4f,
    turn_last: f32,
    flags: u32,
    // Optional placement tint packed as `rgb9e5ufloat`. This reuses a field Bevy reserves
    // for lightmaps, which meshlets do not use.
    color: u32,
    lightmap: u32,
    first_vertex: u32,
    skin: u32,
    // The material's slot in the low half. The high half is for lightmaps.
    material: u32,
    // The voxels' share and pattern, as in `Placed`. Bit 0 is set if the pattern changes
    // from frame to frame.
    tag: u32,
    morph: u32,
    metadata: u32,
}

@group(0) @binding(13) var<storage,read_write> rows:array<Row>;

public fn write_placement(at:u32, batch:Batch, world:mat4x4f, previous:mat4x4f, tag:u32, color:vec3f) {
    rows[at]=table_row(batch, world, previous, tag);
    if batch.first_placement_color!=0u {
        rows[at].color=pack_rgb9e5ufloat(color);
    }
}

fn table_row(batch: Batch, world: mat4x4f, previous: mat4x4f, tag: u32) -> Row {
    let now = transpose(world);
    let before = transpose(previous);
    let turn = inverse_turn(world);
    return Row(
        mat3x4f(now[0], now[1], now[2]), mat3x4f(before[0], before[1], before[2]),
        mat2x4f(vec4f(turn[0], turn[1].x), vec4f(turn[1].yz, turn[2].xy)), turn[2].z,
        batch.mesh_flags, 0u, 0u, 0u, 0xffffffffu, 0xffff0000u | batch.material,
        tag | u32(batch.phase != 0u), 0xffffffffu, 0u,
    );
}
