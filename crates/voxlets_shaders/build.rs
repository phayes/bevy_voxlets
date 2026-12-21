use std::{env, fs, path::PathBuf};
use wesl::{Compiler, resolver::StandardResolver};

fn main() {
    println!("cargo:rerun-if-changed=src");
    let mut resolver = StandardResolver::new("src");
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    resolver.add_package(&workgroup::workgroup::PACKAGE);
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    compiler.options.features.set("voxlet_proxy", false);
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for name in [
        "bake",
        "bin",
        "masks",
        "composite",
        "packet_check",
        "render",
        "cull",
        "counted",
        "table",
        "table_counted",
        "lists",
        "lists_counted",
        "query",
        "query_counted",
        "local",
        "local_counted",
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
        let table = name.starts_with("table");
        let ray = name.starts_with("query");
        let index = ray || name.starts_with("lists");
        let cuts = name.starts_with("cuts");
        let local = name.starts_with("local");
        compiler
            .options
            .features
            .set("voxlet_parent", cuts || table || local);
        compiler.options.features.set("voxlet_cuts", cuts);
        compiler.options.features.set("voxlet_ray", ray);
        compiler.options.features.set("voxlet_index", index);
        compiler.options.features.set("voxlet_table", table);
        compiler.options.features.set("voxlet_counts", counted);
        let root = if counted || table || index || cuts || local || hierarchy {
            "render"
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
}
