use std::{env, fs, path::PathBuf};
use wesl::{Compiler, resolver::StandardResolver};

fn main() {
    println!("cargo:rerun-if-changed=src");
    let mut resolver = StandardResolver::new("src");
    resolver.add_package(&nibe_gpu::nibe_gpu::PACKAGE);
    resolver.add_package(&workgroup::workgroup::PACKAGE);
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for name in [
        "bake",
        "render",
        "cull",
        "counted",
        "table",
        "table_counted",
    ] {
        let counted = name.ends_with("counted");
        let table = name.starts_with("table");
        compiler.options.features.set("voxlet_table", table);
        compiler.options.features.set("voxlet_counts", counted);
        let root = if counted || table { "render" } else { name };
        let module = format!("package::{root}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(format!("{name}.wgsl")), wgsl.to_string()).unwrap();
    }
}
