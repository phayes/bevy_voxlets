use std::{env, fs, path::PathBuf};
use wesl::{Compiler, mangler::EscapeMangler, package::PackageBuilder, resolver::StandardResolver};

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=wesl.toml");
    let packages = [
        &lodlets_core::lodlets_core::PACKAGE,
        &meshlets::meshlets::PACKAGE,
        &nibe_gpu::nibe_gpu::PACKAGE,
        &pecania::pecania::PACKAGE,
        &voxlets::voxlets::PACKAGE,
        &workgroup::workgroup::PACKAGE,
    ];

    // The functions and layouts that other shaders import.
    PackageBuilder::new("lodlets")
        .add_packages(packages)
        .scan_toml(".")
        .expect("scan the shaders")
        .validate()
        .expect("validate the shaders")
        .build_artifact()
        .expect("write the shader package");

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut resolver = StandardResolver::new("shaders");
    for package in packages {
        resolver.add_package(package);
    }
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    // The far mesh bakers read whole fields of voxels.
    compiler.options.features.set("voxlet_field", true);
    compiler.options.features.set("voxlet_proxy", true);
    for name in [
        // Imports models from the GPU.
        "gather",
        "shrink",
        "texels",
        "split",
        "unpacked",
        // Splits pixels between meshlets and voxels.
        "share",
        // Bakes far meshes.
        "proxy_bake",
        "proxy_draw",
        "paint",
        "paint_reference",
        "vertices",
    ] {
        let module = format!("package::{name}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(format!("{name}.wgsl")), wgsl.to_string()).unwrap();
    }

    // Reserving space for far mesh samples, with and without subgroups.
    let constants = workgroup::config::WorkgroupConfig::linear(64)
        .pipeline_constants(&EscapeMangler)
        .unwrap();
    println!("cargo:rustc-env=RESERVE_WIDTH={}", constants[0].0);
    for (subgroups, file) in [(false, "reserve.wgsl"), (true, "reserve_subgroups.wgsl")] {
        let features = &mut compiler.options.features;
        features.set(workgroup::SUBGROUPS_FEATURE, subgroups);
        let wgsl = compiler
            .compile_module(&"package::reserve".parse().unwrap())
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(file), wgsl.to_string()).unwrap();
    }
}
