use std::{env, fs, path::PathBuf};
use wesl::{Compiler, resolver::StandardResolver};

fn main() {
    // Share the real packed-field walk and lighting. This experiment is
    // intentionally outside the plugin workspace and dependency graph.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for dir in ["../../crates/voxlets_shaders/src", "shaders"] {
        println!("cargo:rerun-if-changed={dir}");
        for file in fs::read_dir(dir).unwrap() {
            let file = file.unwrap();
            if file.path().extension().is_some_and(|e| e == "wesl") {
                fs::copy(file.path(), out.join(file.file_name())).unwrap();
            }
        }
    }
    let mut resolver = StandardResolver::new(&out);
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    resolver.add_package(&workgroup::workgroup::PACKAGE);
    resolver.add_package(&pecania::pecania::PACKAGE);
    let mut c = Compiler::new(Default::default()).with_resolver(resolver);
    for feature in [
        "hierarchy",
        "parent",
        "cuts",
        "ray",
        "index",
        "table",
        "counts",
    ] {
        c.options.features.set(format!("voxlet_{feature}"), false);
    }
    c.options.features.set("voxlet_proxy", true);
    for module in [
        "proxy_bake",
        "proxy_draw",
        "proxy_deferred",
        "paint",
        "paint_reference",
    ] {
        let root = format!("package::{module}").parse().unwrap();
        let wgsl = c.compile_module(&root).unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(format!("{module}.wgsl")), wgsl.to_string()).unwrap();
    }

    let constants = workgroup::config::WorkgroupConfig::linear(64)
        .pipeline_constants(&wesl::mangler::EscapeMangler)
        .unwrap();
    println!("cargo:rustc-env=RESERVE_WIDTH={}", constants[0].0);
    for (subgroups, file) in [(false, "reserve.wgsl"), (true, "reserve_subgroups.wgsl")] {
        c.options
            .features
            .set(workgroup::SUBGROUPS_FEATURE, subgroups);
        let wgsl = c
            .compile_module(&"package::reserve".parse().unwrap())
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(file), wgsl.to_string()).unwrap();
    }
}
