use std::{env, fs, path::PathBuf};
use wesl::{Compiler, resolver::StandardResolver};

fn main() {
    println!("cargo:rerun-if-changed=src");
    let mut resolver = StandardResolver::new("src");
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    resolver.add_package(&workgroup::workgroup::PACKAGE);
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for name in ["bake", "render"] {
        let module = format!("package::{name}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(format!("{name}.wgsl")), wgsl.to_string()).unwrap();
    }
}
