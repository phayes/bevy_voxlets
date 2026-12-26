fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=wesl.toml");
    wesl::package::PackageBuilder::new("lodlets")
        .add_packages([
            &nibe_gpu::nibe_gpu::PACKAGE,
            &pecania::pecania::PACKAGE,
            &workgroup::workgroup::PACKAGE,
        ])
        .scan_toml(".")
        .expect("scan LODlets")
        .validate()
        .expect("check LODlets")
        .build_artifact()
        .expect("write LODlets");
}
