// The leading fields of the renderer’s current and previous view uniforms.
public struct View {
    clip:mat4x4f, stable:mat4x4f, world:mat4x4f, pose:mat4x4f,
    eye:mat4x4f, projection:mat4x4f, unproject:mat4x4f,
    camera:vec3f, exposure:f32,
    // Full view followed by this pass's viewport. Upscaling can make their sizes differ.
    whole:vec4f, viewport:vec4f,
}
public struct Previous { eye:mat4x4f, clip:mat4x4f, stable:mat4x4f }
