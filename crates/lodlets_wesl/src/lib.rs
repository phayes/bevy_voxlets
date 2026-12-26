//! Register the `lodlets` shader package and its dependencies with a WESL resolver.
//!
//! ```
//! let mut resolver = wesl::resolver::StandardResolver::new("shaders");
//! for package in lodlets_wesl::shader_packages() {
//!     resolver.add_package(package);
//! }
//! ```
//!
//! Start with `lodlets::handoff` for sample ownership and `lodlets::selection`
//! for LOD decisions. The optional `lodlets::draw` modules use the standard
//! renderer layouts. Leave `voxlet_field` and `voxlet_proxy` disabled (the default)
//! outside the far-mesh baker. The value-only APIs and `lodlets::voxlets::trace` need neither.
//! See the `custom_pipeline` example for caller-owned bindings.
wesl_core::wesl_pkg!(pub lodlets);

/// All packages needed by a shader importing `lodlets`.
pub fn shader_packages() -> impl Iterator<Item = &'static wesl_core::StaticPackage> {
    std::iter::once(&lodlets::PACKAGE).chain(lodlets::PACKAGE.dependencies.iter().copied())
}

/// Binding-free handoff functions for hosts that embed WESL directly.
pub const HANDOFF: &str = include_str!("../shaders/handoff.wesl");
