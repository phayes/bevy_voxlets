// Debug colours distinguish meshlets, voxels and far meshes.
public const MESHLET_PAINT=vec3f(0.9,0.3,0.02);
public const VOXEL_PAINT=vec3f(0.03,0.25,0.85);
public const FAR_PAINT=vec3f(0.85,0.12,0.5);
// Keep some of the original brightness so surface detail shows through the debug colour.
public fn painted(color:vec3f,paint:vec3f)->vec3f{
    let bright=max(color.x,max(color.y,color.z));
    return paint*(0.3+0.7*sqrt(clamp(bright,0.,1.)));
}
public fn screen(p:vec4f)->vec2f{return p.xy/p.w*vec2f(0.5,-0.5)+0.5;}
