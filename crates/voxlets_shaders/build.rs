use std::{env, fs, path::PathBuf};
use wesl::{Compiler, mangler::EscapeMangler, resolver::StandardResolver};
use workgroup::config::WorkgroupConfig;

/// Threads per sorting workgroup. Reserve 16 shared atomic words for every 32 threads.
const SORT_THREADS: u32 = 256;

fn main() {
    println!("cargo:rerun-if-changed=src");
    let mut resolver = StandardResolver::new("src");
    resolver.add_package(&lodlets_core::lodlets_core::PACKAGE);
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    resolver.add_package(&workgroup::workgroup::PACKAGE);
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    compiler.options.features.set("voxlet_proxy", false);
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    let constants = WorkgroupConfig::linear(SORT_THREADS)
        .with_scratch_words(SORT_THREADS)
        .with_atomic_scratch_words(16 * SORT_THREADS.div_ceil(32))
        .pipeline_constants(&EscapeMangler)
        .unwrap();
    let constants = format!("({SORT_THREADS}, &{constants:?})");
    fs::write(out.join("sort_constants.rs"), constants).unwrap();

    for name in [
        "bake",
        "bake_rays",
        "tree",
        "sort",
        "field",
        "encode",
        "gather",
        "shrink",
        "texels",
        "split",
        "unpacked",
        "share",
        "levels",
        "model",
        "bin",
        "masks",
        "composite",
        "packet_check",
        "render",
        "counted",
        "lists",
        "lists_counted",
        "query",
        "query_counted",
        "cuts",
        "cuts_counted",
        "hierarchy",
        "hierarchy_counted",
    ] {
        let hierarchy = name.starts_with("hierarchy");
        if hierarchy && !cfg!(feature = "cut-study") {
            continue;
        }
        compiler.options.features.set("voxlet_hierarchy", hierarchy);
        let counted = name.ends_with("counted");
        let query = name.starts_with("query");
        let ray = query || name == "bake_rays";
        let index = query || name.starts_with("lists");
        let cuts = name.starts_with("cuts");
        compiler.options.features.set("voxlet_cuts", cuts);
        compiler.options.features.set("voxlet_ray", ray);
        compiler.options.features.set("voxlet_index", index);
        compiler.options.features.set("voxlet_counts", counted);
        let model = name == "model";
        compiler.options.features.set("voxlet_model", model);
        let root = if counted || index || cuts || hierarchy || model {
            "render"
        } else if name == "bake_rays" {
            "bake"
        } else {
            name
        };
        let module = format!("package::{root}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        let enable = if ray { "enable wgpu_ray_query;\n" } else { "" };
        fs::write(out.join(format!("{name}.wgsl")), format!("{enable}{wgsl}")).unwrap();
    }

    // Link Pecania's shaders separately so they use its version of Nibe.
    #[cfg(feature = "meshlets")]
    {
        let mut resolver = StandardResolver::new("src");
        resolver.add_package(&lodlets_core::lodlets_core::PACKAGE);
        resolver.add_package(&meshlets::meshlets::PACKAGE);
        for package in pecania::shader_packages() {
            resolver.add_package(package);
        }
        let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
        for name in ["meshlets", "far", "materials"] {
            let materials = name == "materials";
            compiler.options.features.set("materials", materials);
            let module = format!("package::{name}").parse().unwrap();
            let wgsl = compiler
                .compile_module(&module)
                .unwrap_or_else(|e| panic!("{e}"));
            fs::write(out.join(format!("{name}.wgsl")), wgsl.to_string()).unwrap();
        }
    }
}
