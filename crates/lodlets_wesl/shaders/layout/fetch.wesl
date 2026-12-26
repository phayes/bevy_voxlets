// Read the vertices of the meshlets that `pick.wesl` selected. Any vertex shader that draws
// them can use this.
import pecania::meshlets::draw::{corner_vertex, triangle_vertices};
import pecania::meshlets::indices::unpack_index;
import pecania::meshlets::layout::Meshlet;
import package::layout::drawing::{Batch, INDEXED, LEFT_OUT, Placed};

@if(!materials) @group(0) @binding(0) public var<uniform> batch: Batch;
@if(!materials) @group(0) @binding(1) var<storage, read> placed: array<Placed>;
@if(!materials) @group(0) @binding(2) public var<storage, read> visible: array<vec2u>;
// Materials with their own pipelines use groups 0 and 3 themselves.
@if(materials) @group(2) @binding(1) public var<uniform> batch: Batch;
@if(materials) @group(2) @binding(2) var<storage, read> placed: array<Placed>;
@if(materials) @group(2) @binding(3) public var<storage, read> visible: array<vec2u>;

@group(1) @binding(1) var<storage, read> meshlets: array<Meshlet>;
@group(1) @binding(2) var<storage, read> lists: array<u32>;
@group(1) @binding(3) var<storage, read> triangles: array<u32>;
// Twelve floats per vertex in order. Position uses three, UV two, normal three and tangent four.
// Optional colours follow the entire vertex list, with three floats per vertex in RGB order.
@group(1) @binding(4) public var<storage, read> vertices: array<f32>;

// Placement, its row in `placed`, vertex index and meshlet index for one triangle corner.
// `triangle` is only known if one of the meshlet's vertices has no normal.
public struct Source { own: Placed, place: u32, vertex: u32, meshlet: u32, triangle: u32 }

// Pass the vertex shader's instance index and vertex index.
public fn source(instance: u32, index: u32) -> Source {
    if (index & INDEXED) != 0u {
        // The index buffer already names a vertex that several triangles can share.
        let at = unpack_index(index & ~INDEXED);
        let own = visible[batch.first_visible + at.slot];
        let vertex = lists[meshlets[own.y].first_vertex + at.vertex];
        return Source(placed[own.x], own.x, vertex, own.y, 0u);
    }
    let first = select(batch.first_visible, batch.first_left_out, (index & LEFT_OUT) != 0u);
    let own = visible[first + instance];
    let corner = index & ~LEFT_OUT;
    // Swap the last two corners to restore front faces after a reflection.
    var k = corner;
    if placed[own.x].mirrored != 0u && k % 3u != 0u { k = 3u * (k / 3u) + 3u - k % 3u; }
    let vertex = corner_vertex(&lists, &triangles, meshlets[own.y], k);
    return Source(placed[own.x], own.x, vertex, own.y, corner / 3u);
}

public fn vec3_at(i: u32) -> vec3f { return vec3f(vertices[i], vertices[i + 1u], vertices[i + 2u]); }

// Returns the vertex's linear RGB multiplier, or white to leave the material unchanged.
public fn vertex_color(vertex: u32) -> vec3f {
    if batch.first_vertex_color == 0u { return vec3f(1.); }
    return vec3_at(batch.first_vertex_color + 3u * vertex);
}

fn largest(v: vec3f) -> f32 { return max(abs(v.x), max(abs(v.y), abs(v.z))); }

// Face normal in mesh coordinates. Only its direction matters.
public fn facing(meshlet: u32, triangle: u32) -> vec3f {
    var corners = 12u * triangle_vertices(&lists, &triangles, meshlets[meshlet], triangle);
    // Saving can rotate the corner order. Always start at the lowest vertex index.
    let first = min(corners.x, min(corners.y, corners.z));
    if corners.y == first { corners = corners.yzx; } else if corners.z == first { corners = corners.zxy; }
    let a = vec3_at(corners.x);
    let x = vec3_at(corners.y) - a;
    let y = vec3_at(corners.z) - a;
    // Scale short edges before taking their cross product to avoid underflow.
    return cross(x / max(largest(x), 1e-37), y / max(largest(y), 1e-37));
}
