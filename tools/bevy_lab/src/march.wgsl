// Flat colour visibility and depth only. The camera origin is translated
// to the plane through the crown centre to keep local coordinates small.
struct Params {
    size: vec4u, // dimensions in cells, foreground test
    image: vec4u, // width, height, method, seed
    eye: vec4f, // camera relative to grid, far plane relative to centre
    right: vec4f, // horizontal span, camera distance to centre
    up: vec4f, // vertical span, bounding radius
    dir: vec4f, // unit ray direction, cell width
}

@group(0) @binding(0) var<uniform> config: Params;
@group(0) @binding(1) var<storage,read> blocks: array<u32>;
@group(0) @binding(2) var<storage,read_write> pixels: array<vec4f>;

const EMPTY = 0xffffffffu;
const INTEGRATE = 0u;
const FIRST_HIT = 1u;
const MASK = 2u;

// 23 random bits, so neither endpoint rounds into the sample interval.
fn draw(key: u32) -> f32 {
    let state = key * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (f32(((word >> 22u) ^ word) >> 9u) + 0.5) / 8388608.0;
}

fn lookup(cell: vec3u) -> u32 {
    let extent = config.size.xyz / 4u;
    let q = cell / 4u;
    let block = 3u * (q.x + extent.x * (q.y + extent.y * q.z));
    let b = cell % 4u;
    let bit = b.x + 4u * (b.y + 4u * b.z);
    let half_index = bit >> 5u;
    let word = blocks[block + half_index];
    let flag = 1u << (bit & 31u);
    if (word & flag) == 0u { return EMPTY; }
    var rank = countOneBits(word & (flag - 1u));
    if half_index != 0u { rank += countOneBits(blocks[block]); }
    let stride = select(2u, 1u, config.image.z == MASK);
    return 3u * extent.x * extent.y * extent.z + stride * (blocks[block+2u] + rank);
}

// Mean of a truncated exponential on a unit interval.
fn centroid(t: f32) -> f32 {
    if t < 0.1 { return 0.5 - t / 12.0 + t*t*t / 720.0; }
    let s = exp(-t);
    return 1.0 / t - s / (1.0 - s);
}

fn trace(origin:vec3f, far:f32, key:u32) -> vec4f {
    let d = config.dir.xyz;
    let h = config.dir.w;
    let dims = config.size.xyz;
    let middle = vec3i(dims / 2u);
    let hi = vec3f(middle) * h;
    let miss = vec4f(1.,0.,0.,-1.);
    var entry = -config.right.w;
    var end = far;
    for (var i=0u; i<3u; i++) {
        if d[i] == 0. {
            if origin[i] < -hi[i] || origin[i]>=hi[i] { return miss; }
        } else {
            let a = (-hi[i]-origin[i])/d[i];
            let b = (hi[i]-origin[i])/d[i];
            entry = max(entry,min(a,b));
            end = min(end,max(a,b));
        }
    }
    if entry>=end { return miss; }

    var cell = clamp(vec3i(floor((origin + d*entry)/h))+middle,vec3i(0),vec3i(dims)-1);
    let step = vec3i(sign(d));
    // Reconstruct crossing times from the integer cell each step. Repeated
    // additions lose low bits and can move a hit across a gap in the canopy.
    let parallel = d==vec3f(0.);
    let inverse = 1. / select(d,vec3f(1.),parallel);
    let forward = select(vec3i(0),vec3i(1),d>vec3f(0.));

    var budget = 0.;
    if config.image.z == FIRST_HIT { budget = -log(1.-draw(key)); }
    var transmittance = 1.;
    var mass = 0.;
    var rear = 0.;
    var moment = 0.;
    for (var n=0u; n<dims.x+dims.y+dims.z+3u; n++) {
        let plane = vec3f(cell+forward-middle)*h;
        let next = select((plane-origin)*inverse,vec3f(1e30),parallel);
        let exit = min(end,min(next.x,min(next.y,next.z)));
        if exit>entry {
            let slot = lookup(vec3u(cell));
            if slot!=EMPTY {
                let start_distance = entry + config.right.w;
                if config.image.z == MASK {
                    return vec4f(0.,0.,f32(blocks[slot]),start_distance);
                }
                let rate = bitcast<f32>(blocks[slot]);
                let attr = bitcast<f32>(blocks[slot+1u]);
                let tau = rate*(exit-entry);
                if config.image.z == FIRST_HIT {
                    if budget < tau {
                        let material = select(0.,1.,draw(key ^ 0x632be59bu)<attr);
                        return vec4f(0.,0.,material,start_distance+budget/rate);
                    }
                    budget -= tau;
                } else {
                    var opacity = 1. - exp(-tau);
                    if tau < 0.01 { opacity = tau * (1. - tau*(0.5-tau/6.)); }
                    let w = transmittance * opacity;
                    moment += w * (start_distance + centroid(tau)*(exit-entry));
                    rear += w * attr;
                    mass += w;
                    transmittance *= 1. - opacity;
                }
            }
        }
        if exit>=end { break; }
        let crossed = next<=vec3f(exit);
        cell += select(vec3i(0),step,crossed);
        if any(cell<vec3i(0)) || any(cell>=vec3i(dims)) { break; }
        entry = max(entry,exit);
    }
    if mass<=0. { return miss; }
    return vec4f(transmittance,0.,rear,moment/mass);
}

@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy>=config.image.xy) { return; }
    // Subtract the centre in pixel units before normalizing to avoid losing
    // the low bits of a small offset close to the middle of a large viewport.
    let size = vec2f(config.image.xy);
    let offset = (vec2f(id.xy)+0.5-0.5*size)/size;
    let index = id.x + config.image.x*id.y;
    let key = index ^ (config.image.w * 0x9e3779b9u);
    let origin = config.eye.xyz + offset.x*config.right.xyz - offset.y*config.up.xyz;
    var far = config.eye.w;
    // Three screen-space strips at the front, middle and back of the grid.
    let band = (21u * id.x) / config.image.x;
    if config.size.w!=0u && (band==8u || band==10u || band==12u) {
        far = min(far,select(select(config.up.w,0.,band==10u),-config.up.w,band==8u));
    }
    var p = trace(origin,far,key);
    if far<config.eye.w {
        let depth = (1.-p.x)*max(p.w,0.) + p.x*(far+config.right.w);
        p = vec4f(0.,p.x,p.z,depth);
    }
    // Sky, foreground, rear leaf, conditional depth. Foliage is the residual.
    pixels[index] = p;
}
