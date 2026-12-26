use std::{env, fs, path::PathBuf};
use wesl::{Compiler, mangler::EscapeMangler, resolver::StandardResolver};
use workgroup::config::WorkgroupConfig;

/// Threads per sorting workgroup. Reserve 16 shared atomic words for every 32 threads.
const SORT_THREADS: u32 = 256;

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    models();
    meshlets();
    voxels();
}

fn resolver(root: &str) -> StandardResolver {
    let mut resolver = StandardResolver::new(root);
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    resolver
}

fn models() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let resolver = resolver("shaders");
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

fn meshlets() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let out = out.join("meshlets");
    fs::create_dir_all(&out).unwrap();
    let resolver = resolver("shaders/meshlets");
    let compiler = Compiler::new(Default::default()).with_resolver(resolver);
    for name in ["mark", "pick", "pyramid", "spread"] {
        let module = format!("package::{name}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(format!("{name}.wgsl")), wgsl.to_string()).unwrap();
    }
}

fn voxels() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let out = out.join("voxels");
    fs::create_dir_all(&out).unwrap();
    let resolver = resolver("shaders/voxels");
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    for name in [
        "bake",
        "bake_rays",
        "tree",
        "sort",
        "field",
        "encode",
        "levels",
        "share",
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
