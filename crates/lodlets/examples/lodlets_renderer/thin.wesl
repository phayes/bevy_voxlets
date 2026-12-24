// This app's own settings for leaves. Triangles, voxels and far meshes all read them, so that
// leaves look the same after they change from one to another.
struct Leaf {
    // How much light shines through, from 0 to 1.
    thin: f32,
    // How much lighter the vein is than the rest of the leaf.
    vein: f32,
}

@group(3) @binding(0) var<uniform> leaf: Leaf;
