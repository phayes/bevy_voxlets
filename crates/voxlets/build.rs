use std::{env, fs, path::PathBuf};
use wesl::{Compiler, mangler::EscapeMangler, package::PackageBuilder, resolver::StandardResolver};
use workgroup::config::WorkgroupConfig;

/// Threads per sorting workgroup. Reserve 16 shared atomic words for every 32 threads.
const SORT_THREADS: u32 = 256;

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=wesl.toml");
    let packages = [
        &lodlets_core::lodlets_core::PACKAGE,
        &nibe_gpu::nibe_gpu::PACKAGE,
        &workgroup::workgroup::PACKAGE,
    ];

    // The functions and layouts that other shaders import.
    PackageBuilder::new("voxlets")
        .add_packages(packages)
        .scan_toml(".")
        .expect("scan the shaders")
        .validate()
        .expect("validate the shaders")
        .build_artifact()
        .expect("write the shader package");

    // The compute shaders for baking and for choosing voxel sizes.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut resolver = StandardResolver::new("shaders");
    for package in packages {
        resolver.add_package(package);
    }
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    for name in [
        "bake",
        "bake_rays",
        "tree",
        "sort",
        "field",
        "encode",
        "levels",
        "spread",
    ] {
        let rays = name == "bake_rays";
        compiler.options.features.set("voxlet_ray", rays);
        let root = if rays { "bake" } else { name };
        let module = format!("package::{root}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        let enable = if rays { "enable wgpu_ray_query;\n" } else { "" };
        fs::write(out.join(format!("{name}.wgsl")), format!("{enable}{wgsl}")).unwrap();
    }

    let constants = WorkgroupConfig::linear(SORT_THREADS)
        .with_scratch_words(SORT_THREADS)
        .with_atomic_scratch_words(16 * SORT_THREADS.div_ceil(32))
        .pipeline_constants(&EscapeMangler)
        .unwrap();
    let constants = format!("({SORT_THREADS}, &{constants:?})");
    fs::write(out.join("sort_constants.rs"), constants).unwrap();
}
