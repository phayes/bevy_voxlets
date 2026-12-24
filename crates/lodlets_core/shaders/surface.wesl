// What a point on a surface looks like, ready for your own lighting or G-buffer.
public struct Surface {
    // Linear colour.
    color:vec3f,
    // Opacity from 0 to 1. Only meshlets can have less than 1.
    alpha:f32,
    // Unit vector in world space, on the side that the camera sees.
    normal:vec3f,
    // From 0 for a mirror to 1 for completely matte, as artists set it.
    roughness:f32,
    // From 0 for materials such as wood and stone to 1 for bare metal.
    metallic:f32,
    // Head-on reflection of a surface that isn't metal. 0.5 reflects 4% of the light.
    reflectance:f32,
    // Fraction of indirect light that reaches the surface.
    occlusion:f32,
    // Linear colour of the light that it gives off.
    glow:vec3f,
}

// Voxels and far meshes don't store these, so all of them are equally matte. Must match
// the constants in `model.rs` of the `lodlets` crate.
public const VOXEL_ROUGHNESS=0.82;
public const VOXEL_REFLECTANCE=77./255.;
// A surface with the finish of voxels.
public fn matte(color:vec3f,normal:vec3f)->Surface{
    return Surface(color,1.,normal,VOXEL_ROUGHNESS,0.,VOXEL_REFLECTANCE,1.,vec3f(0.));
}

// Debug colours distinguish meshlets, voxels and far meshes.
public const MESHLET_PAINT=vec3f(0.9,0.3,0.02);
public const VOXEL_PAINT=vec3f(0.03,0.25,0.85);
public const FAR_PAINT=vec3f(0.85,0.12,0.5);
// Keep some of the original brightness so surface detail shows through the debug colour.
public fn painted(color:vec3f,paint:vec3f)->vec3f{
    let bright=max(color.x,max(color.y,color.z));
    return paint*(0.3+0.7*sqrt(clamp(bright,0.,1.)));
}
// Where a point in clip space appears in the image, from 0 to 1 with Y pointing down.
public fn screen(p:vec4f)->vec2f{return p.xy/p.w*vec2f(0.5,-0.5)+0.5;}
