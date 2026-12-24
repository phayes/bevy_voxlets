// What our own shaders for meshlets and far meshes know about the view and its objects.
import package::bevy::{Previous, View};
import package::drawing::Object;
import package::fade::volume_pixel;

@group(0) @binding(3) var<storage, read> objects: array<Object>;
@group(2) @binding(0) var<uniform> view: View;
@group(2) @binding(1) var<uniform> previous: Previous;

// Enable when placements give pixels to voxels or fade out.
@id(1) override FADES: bool = false;

fn relinquished(clip: vec4f, tag: u32, phase: u32) -> bool {
    return FADES && volume_pixel(clip.xy, tag, phase);
}
