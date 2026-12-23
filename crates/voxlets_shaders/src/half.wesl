// For consistent results across GPUs, round each value to the nearest 16-bit
// float before packing. Halfway cases go to the value whose last bit is 0.
fn pack_nearest(v:vec2f)->u32 {
    let bits=bitcast<vec2u>(v);
    let normal=bitcast<vec2f>((bits+0xfffu+((bits>>vec2u(13u))&vec2u(1u)))&vec2u(0xffffe000u));
    // Near zero, 16-bit floats are 2^-24 apart. Scale each step to 1 for rounding.
    let small=round(v*16777216.)/16777216.;
    return pack2x16float(select(normal,small,abs(v)<vec2f(0.00006103515625)));
}
