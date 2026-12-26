import lodlets::selection::{projected_scale, level_fits, far_eligible, meshlet_visible};
import lodlets::scene::part_seed;
import lodlets::handoff::{sample_tag, voxel_share, volume_pixel};
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::MeshletView;

@fragment fn pixel(@builtin(position) p: vec4f) -> @location(0) u32 {
    let scale = projected_scale(mat4x4f(), vec2f(1024.), p.w);
    let share = voxel_share(scale, 1.);
    let tag = sample_tag(share, part_seed(42u, 0u));
    let own = volume_pixel(p.xy, tag, 3u);
    let ready = level_fits(1u, 0u, scale, 1.);
    let seen = meshlet_visible(MeshletView(), MeshletBounds(), true);
    return select(0u, tag, own && far_eligible(false, ready, seen));
}
