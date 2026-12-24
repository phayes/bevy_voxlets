// What shaders for meshlets and far meshes know about the view and its objects. Materials with
// their own pipelines can't use this, because they bind other things in group 2.
import package::drawing::Object;
import lodlets_core::fade::volume_pixel;
import lodlets_core::view::{Previous, View};

@group(0) @binding(3) public var<storage, read> objects: array<Object>;
@group(2) @binding(0) public var<uniform> view: View;
@group(2) @binding(1) public var<uniform> previous: Previous;

// Enable when placements give pixels to voxels or fade out.
@id(1) override FADES: bool = false;

public fn relinquished(clip: vec4f, tag: u32, phase: u32) -> bool {
    return FADES && volume_pixel(clip.xy, tag, phase);
}
