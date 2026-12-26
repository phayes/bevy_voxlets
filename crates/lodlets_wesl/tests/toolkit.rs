use wesl::{Compiler, resolver::StandardResolver};

fn compile(module: &str) -> naga::Module {
    let mut resolver = StandardResolver::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/shaders"));
    for package in lodlets_wesl::shader_packages() {
        resolver.add_package(package);
    }
    let source = Compiler::new(Default::default())
        .with_resolver(resolver)
        .compile_module(&format!("package::{module}").parse().unwrap())
        .unwrap()
        .to_string();
    let shader = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&shader)
    .unwrap();
    shader
}

#[test]
fn decisions_need_no_renderer_state() {
    assert!(compile("decide").global_variables.is_empty());
}

#[test]
fn trace_needs_only_the_callers_field() {
    let shader = compile("trace");
    let bindings: Vec<_> = shader
        .global_variables
        .iter()
        .filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding)))
        .collect();
    assert_eq!(bindings, [(2, 5)]);
    assert!(shader.overrides.is_empty());
}
