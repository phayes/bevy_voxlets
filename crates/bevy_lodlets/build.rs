use std::{env, fs, path::PathBuf};
use wesl::{Compiler, resolver::StandardResolver};

/// Shaders to compile: their file in `shaders`, the features to turn on, and the output's name.
const SHADERS: [(&str, &[&str], &str); 10] = [
    ("composite", &[], "composite"),
    ("model", &[], "model"),
    ("model", &["early_depth"], "early_model"),
    (
        "model",
        &["early_depth", "recolor"],
        "early_recolored_model",
    ),
    ("model", &["recolor"], "recolored_model"),
    ("far", &[], "far"),
    ("far", &["recolor"], "recolored_far"),
    ("meshlets", &[], "meshlets"),
    ("materials", &["materials"], "materials"),
    ("materials", &["materials", "moving"], "moving_materials"),
];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    // Use the very same selection kernel as the general renderer. Only this
    // specialization imports a writer for Bevy's placement layout.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let pick = "../lodlets_wgpu/shaders/meshlets/pick.wesl";
    println!("cargo:rerun-if-changed={pick}");
    let root = out.join("selection");
    fs::create_dir_all(&root).unwrap();
    fs::copy(pick, root.join("pick.wesl")).unwrap();
    fs::copy("shaders/placement.wesl", root.join("placement.wesl")).unwrap();
    let mut selection = StandardResolver::new(&root);
    let mut resolver = StandardResolver::new("shaders");
    for package in lodlets_wesl::shader_packages() {
        selection.add_package(package);
        resolver.add_package(package);
    }
    let mut compiler = Compiler::new(Default::default()).with_resolver(resolver);

    let mut pick = Compiler::new(Default::default()).with_resolver(selection);
    pick.options.features.set("placement_table", true);
    let shader = pick
        .compile_module(&"package::pick".parse().unwrap())
        .unwrap_or_else(|e| panic!("{e}"));
    fs::write(out.join("pick.wgsl"), shader.to_string()).unwrap();
    for (file, features, name) in SHADERS {
        let own = &mut compiler.options.features;
        for feature in ["materials", "moving", "recolor", "early_depth"] {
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
