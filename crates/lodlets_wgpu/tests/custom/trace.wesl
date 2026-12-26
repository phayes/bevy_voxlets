import lodlets::voxlets::{Ray, trace};
@group(0) @binding(5) var<storage,read> data: array<u32>;
@group(0) @binding(6) var<storage,read_write> hits: array<u32>;

@compute @workgroup_size(1)
fn probe() {
    for (var i=0u; i<2u; i++) {
        let ray=Ray(vec3f(0.5+f32(i),0.5,-1.),vec3f(0.,0.,1.));
        hits[i]=trace(&data,data[0]!=0u,vec3f(),1.,vec3u(4u),0u,7u,ray,8.,7u).offset;
    }
}
