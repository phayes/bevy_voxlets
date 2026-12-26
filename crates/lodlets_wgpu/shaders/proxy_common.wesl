public struct Grid {
    world:mat4x4f, local:mat4x4f, // Rigid transform from tile to world and its inverse.
    dims:vec3u, pad:u32, // Cell counts along X, Y and Z.
    span:vec3f, threshold:f32,
    first:u32, count:u32, capacity:u32, budget:u32, // Instance range, bin limit and quad limit.
    side:u32, width:u32, seed:u32, fade:u32, // Patch side and atlas row width in texels.
    pixels:f32, error:f32, reserved:vec2f,
}
public fn axis(k:u32)->vec3u {return vec3u(vec3u(0u,1u,2u)==vec3u(k));}
public fn index_of(p:vec3u,d:vec3u)->u32 {return p.x+d.x*(p.y+p.z*d.y);}
public fn chart_coord(id:u32,st:vec2f,side:u32,width:u32)->vec2i {
    let tile=vec2u(st);
    let ij=min(vec2u(fract(st)*f32(side)),vec2u(side-1u));
    let slot=(id+tile.x+4u*tile.y)*side*side+ij.x+side*ij.y;
    return vec2i(i32(slot%width),i32(slot/width));
}
public fn tangents(k:u32)->vec2u {return vec2u((k+1u)%3u,(k+2u)%3u);}
public fn lattice(quad:vec4u)->vec3u {return quad.xyz+(quad.w&1u)*axis((quad.w>>1u)&3u);}
fn patch_uv(offset:vec3u,k:u32)->vec2u{
    let uv=tangents(k);
    return vec2u(offset[uv.x],offset[uv.y])%4u;
}

public fn fitted_alpha(pair:vec4u,toward_eye:vec3f,directional:bool)->f32 {
    var coverage=f32(pair.x>>24u)/255.;
    if directional {
        let a=vec3f(coverage,unpack4x8unorm(pair.y).xy);
        coverage=dot(a,toward_eye*toward_eye);
        if pair.z!=0u {
            let cross_terms=unpack4x8snorm(pair.z).xyz;
            coverage=saturate(coverage+dot(cross_terms,2.*toward_eye.yzx*toward_eye.zxy));
        }
    }
    return coverage;
}
