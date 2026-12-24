// A random number between 0 and 1. The same key always gives the same number, and the baker for
// the CPU gets the same one.
fn jitter(key:u32)->f32 {
    var x=key;
    x=(x^(x>>16u))*0x7feb352du;
    x=(x^(x>>15u))*0x846ca68bu;
    x=x^(x>>16u);
    return (f32(x&65535u)+0.5)/65536.;
}
