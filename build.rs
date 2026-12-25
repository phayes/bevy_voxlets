use std::{env, fs, path::PathBuf};
use wesl::{Compiler, resolver::StandardResolver};

/// Shaders to compile: their file in `shaders`, the features to turn on, and the output's name.
const SHADERS: [(&str, &[&str], &str); 8] = [
    ("composite", &[], "composite"),
    ("model", &[], "model"),
    ("model", &["recolor"], "recolored_model"),
    ("far", &[], "far"),
    ("far", &["recolor"], "recolored_far"),
    ("meshlets", &[], "meshlets"),
    ("materials", &["materials"], "materials"),
    ("materials", &["materials", "moving"], "moving_materials"),
];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let mut resolver = StandardResolver::new("shaders");
    resolver.add_package(&lodlets_core::lodlets_core::PACKAGE);
    resolver.add_package(&meshlets::meshlets::PACKAGE);
    resolver.add_package(&voxlets::voxlets::PACKAGE);
    resolver.add_package(&lodlets::lodlets::PACKAGE);
    for package in pecania::shader_packages() {
        resolver.add_package(package);
    }
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);

    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for (file, features, name) in SHADERS {
        let own = &mut compiler.options.features;
        for feature in ["materials", "moving", "recolor"] {
            own.set(feature, features.contains(&feature));
        }
        own.set("voxlet_field", false);
        own.set("voxlet_proxy", false);
        // An app adds a function that is still missing here. A test checks the result.
        let open = ["moving", "recolor"].iter().any(|f| features.contains(f));
        compiler.options.validate = !open;

        let module = format!("package::{file}").parse().unwrap();
        let wgsl = compiler
            .compile_module(&module)
            .unwrap_or_else(|e| panic!("{e}"));
        fs::write(out.join(format!("{name}.wgsl")), wgsl.to_string()).unwrap();
    }
}
