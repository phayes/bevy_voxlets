use std::{env, fs, iter::once, path::PathBuf};
use wesl::{Compiler, package::PackageBuilder, resolver::StandardResolver};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=wesl.toml");
    let core = &lodlets_core::lodlets_core::PACKAGE;

    // The functions and layouts that other shaders import.
    PackageBuilder::new("meshlets")
        .add_packages([
            core,
            &nibe_gpu::nibe_gpu::PACKAGE,
            &pecania::pecania::PACKAGE,
        ])
        .scan_toml(".")
        .expect("scan the shaders")
        .validate()
        .expect("validate the shaders")
        .build_artifact()
        .expect("write the shader package");

    // The compute shaders that prepare and select meshlets.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut resolver = StandardResolver::new("shaders");
    for package in once(core).chain(pecania::shader_packages()) {
        resolver.add_package(package);
    }
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    for name in ["mark", "pick", "pyramid", "spread"] {
        let module = format!("package::{name}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(format!("{name}.wgsl")), wgsl.to_string()).unwrap();
    }
}
