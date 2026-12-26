// Pure selection functions. Viewport dimensions are in pixels.
import pecania::meshlets::bounds::MeshletBounds;
import pecania::meshlets::cull::{MeshletView, in_view, sees_meshlet};

public fn projected_scale(clip: mat4x4f, viewport: vec2f, distance: f32) -> f32 {
    let rows = transpose(clip);
    let most = max(length(rows[0].xyz) * viewport.x, length(rows[1].xyz) * viewport.y);
    return most / (2. * max(abs(distance), 1e-5));
}

// Visit levels from coarse to fine. Level zero always wins if no other level fits.
// Previous is one plus the previous index, or zero when history is unavailable.
public fn level_fits(level: u32, previous: u32, pixels: f32, limit: f32) -> bool {
    let margin = select(select(0.9, 1.1, level < previous), 1., previous == 0u);
    return level == 0u || pixels <= limit * margin;
}

// A far group is ready once its members have switched fully to voxels.
public fn far_eligible(shadow: bool, group_ready: bool, allowed: bool) -> bool {
    return !shadow && group_ready && allowed;
}

public fn meshlet_visible(view: MeshletView, bounds: MeshletBounds, two_sided: bool) -> bool {
    if two_sided { return in_view(view, bounds); }
    return sees_meshlet(view, bounds);
}
