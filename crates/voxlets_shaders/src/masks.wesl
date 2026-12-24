// One workgroup per instance. Project occupied brick bounds into the same
// clipped NDC rectangle used by the candidate test. The mask only rejects
// empty space. Ray integration and stochastic ownership stay in the draw.
import package::voxel_view::view;
import package::voxels::{items,word,directory,EMPTY,PACKED,GROUPED};

@group(0) @binding(9) var<storage,read_write> offsets:array<u32>;
var<workgroup> rows:array<atomic<u32>,8>;

// Fold the two 4x4x2 halves into independent sets of occupied coordinates.
// The extents include both faces of the first and last occupied cells.
fn axes(bits:vec2u)->vec3u {
    let xy=bits.x|bits.y;
    let plane=xy|(xy>>16u);
    let columns=plane|(plane>>8u);
    let lines=plane|(plane>>2u);
    let y=(lines|(lines>>1u))&0x1111u;
    let z=vec4u(bits.x&65535u,bits.x>>16u,bits.y&65535u,bits.y>>16u);
    return vec3u((columns|(columns>>4u))&15u,y,dot(vec4u(z!=vec4u(0u)),vec4u(1u,2u,4u,8u)));
}

fn cover(low:vec2u,high:vec2u) {
    let span=(2u<<high.x)-(1u<<low.x);
    for(var y=low.y;y<=high.y;y++) {
        atomicOr(&rows[y/2u],span<<((y&1u)*16u));
    }
}

@compute @workgroup_size(64)
fn project_masks(@builtin(workgroup_id) group:vec3u,@builtin(num_workgroups) shape:vec3u,
                 @builtin(local_invocation_index) lane:u32) {
    let id=group.x+group.y*shape.x;
    let count=arrayLength(&items);
    if id>=count {return;}
    let item=items[id];
    let base=offsets[id+1u];
    let dim=item.dims/4u;
    let n=dim.x*dim.y*dim.z;
    let m=view.clip*item.model;
    let r=item.rect;
    let scale=16./(r.zw-r.xy);
    let pad=1./view.viewport.zw;
    for(var i=lane;i<n;i+=64u) {
        let q=vec3u(i%dim.x,(i/dim.x)%dim.y,i/(dim.x*dim.y));
        var h=base+select(0u,4u,PACKED)+3u*i;
        if GROUPED && (word(base)&8u)!=0u {
            h=directory(base,dim,q);
            if h==EMPTY {continue;}
        }
        let bits=vec2u(word(h),word(h+1u));
        if (bits.x|bits.y)==0u {continue;}
        let a=axes(bits);
        let step=vec3u(1u,4u,1u);
        let lo=vec3f(q*4u+countTrailingZeros(a)/step);
        let hi=vec3f(q*4u+firstLeadingBit(a)/step+1u);
        let mid=item.lower+(lo+hi)*(0.5*item.edge);
        let half_size=(hi-lo)*(0.5*item.edge);
        let c=m*vec4f(mid,1.);
        let e=abs(m[0])*half_size.x+abs(m[1])*half_size.y+abs(m[2])*half_size.z;
        // A box crossing the eye can project anywhere. Keep all rays.
        if c.w-e.w<=max(1e-5,abs(c.w)*1e-5) {
            cover(vec2u(0u),vec2u(15u));
            break;
        }
        // Interval division contains the perspective projection of all
        // eight corners, including under reflection and shear.
        let b=c.xy-e.xy;
        let t=c.xy+e.xy;
        let min_xy=min(b/(c.w-e.w),b/(c.w+e.w))-pad;
        let max_xy=max(t/(c.w-e.w),t/(c.w+e.w))+pad;
        let low=vec2u(clamp((min_xy-r.xy)*scale,vec2f(0.),vec2f(15.)));
        let high=vec2u(clamp((max_xy-r.xy)*scale,vec2f(0.),vec2f(15.)));
        cover(low,high);
    }
    workgroupBarrier();
    if lane<8u {offsets[1u+count+id*8u+lane]=atomicLoad(&rows[lane]);}
}
