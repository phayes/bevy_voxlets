fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=wesl.toml");
    wesl::package::PackageBuilder::new("lodlets_core")
        .scan_toml(".")
        .expect("scan the shaders")
        .validate()
        .expect("validate the shaders")
        .build_artifact()
        .expect("write the shader package");
}
