// Limits how far a vertex shader moves things. Culling relies on these limits.
import package::layout::drawing::Placed;

// The part of an offset that the object makes now, in world units. An offset beyond the
// object's reach gets shorter.
public fn offset_now(own: Placed, offset: vec3f) -> vec3f {
    return limited(offset, own.reach, unpack2x16unorm(own.strengths).x);
}

// The same for the last frame.
public fn offset_before(own: Placed, offset: vec3f) -> vec3f {
    return limited(offset, own.reach, unpack2x16unorm(own.strengths).y);
}

fn limited(offset: vec3f, reach: f32, strength: f32) -> vec3f {
    return offset * (strength * min(1., reach / max(length(offset), 1e-30)));
}

// Turns an offset in the world into one in the mesh. Pass the columns of the transform from
// mesh space to world space, without the translation.
public fn into_mesh(m: mat3x3f, offset: vec3f) -> vec3f {
    let sides = mat3x3f(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
    return offset * sides * (1. / dot(m[0], sides[0]));
}
