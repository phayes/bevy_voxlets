use std::{env, fs, path::PathBuf};
use wesl::{Compiler, resolver::StandardResolver};

fn main() {
    println!("cargo:rerun-if-changed=src");
    let mut resolver = StandardResolver::new("src");
    resolver.add_package(&lodlets_core::lodlets_core::PACKAGE);
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    resolver.add_package(&voxlets::voxlets::PACKAGE);
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    compiler.options.features.set("voxlet_proxy", false);
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());

    for name in [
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
        let index = query || name.starts_with("lists");
        let cuts = name.starts_with("cuts");
        compiler.options.features.set("voxlet_cuts", cuts);
        compiler.options.features.set("voxlet_ray", query);
        compiler.options.features.set("voxlet_index", index);
        compiler.options.features.set("voxlet_counts", counted);
        compiler
            .options
            .features
            .set("voxlet_field", name != "model");
        let root = if counted || index || cuts || hierarchy {
            "render"
        } else {
            name
        };
        let module = format!("package::{root}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        let enable = if query {
            "enable wgpu_ray_query;\n"
        } else {
            ""
        };
        fs::write(out.join(format!("{name}.wgsl")), format!("{enable}{wgsl}")).unwrap();
    }

    // Link Pecania's shaders separately so they use its version of Nibe.
    #[cfg(feature = "meshlets")]
    {
        let mut resolver = StandardResolver::new("src");
        resolver.add_package(&lodlets_core::lodlets_core::PACKAGE);
        resolver.add_package(&lodlets::lodlets::PACKAGE);
        resolver.add_package(&meshlets::meshlets::PACKAGE);
        resolver.add_package(&voxlets::voxlets::PACKAGE);
        for package in pecania::shader_packages() {
            resolver.add_package(package);
        }
        let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
        for name in ["meshlets", "far", "materials", "proxy_deferred"] {
            let features = &mut compiler.options.features;
            features.set("materials", name == "materials");
            features.set("voxlet_proxy", name == "proxy_deferred");
            let module = format!("package::{name}").parse().unwrap();
            let wgsl = compiler
                .compile_module(&module)
                .unwrap_or_else(|e| panic!("{e}"));
            fs::write(out.join(format!("{name}.wgsl")), wgsl.to_string()).unwrap();
        }
    }
}
