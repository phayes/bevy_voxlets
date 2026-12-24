// Round to the nearest 16-bit float before packing so GPUs agree.
// Break ties by choosing the value with a zero in the last bit.
fn pack_nearest(v:vec2f)->u32 {
    let bits=bitcast<vec2u>(v);
    let normal=bitcast<vec2f>((bits+0xfffu+((bits>>vec2u(13u))&vec2u(1u)))&vec2u(0xffffe000u));
    // Near zero, multiply by 2^24 so adjacent half-precision values are one integer apart.
    let small=round(v*16777216.)/16777216.;
    return pack2x16float(select(normal,small,abs(v)<vec2f(0.00006103515625)));
}
