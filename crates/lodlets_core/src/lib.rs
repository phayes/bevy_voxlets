//! What the meshlet and voxel renderers of LODlets must do in the same way.
//!
//! Both draw parts of the same picture, so they have to agree on what a camera sees and on
//! which of them draws each sample. An app normally gets everything here through the
//! `meshlets`, `voxlets` or `lodlets` crate.
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod ids;
#[cfg(feature = "gpu")]
pub mod readback;
pub mod rules;
pub mod view;

wesl_core::wesl_pkg!(pub lodlets_core);

/// WESL source of the `fade` shader module, for programs that can't link the shader package.
/// It imports nothing, so you can append it to another module.
pub const FADE: &str = include_str!("../shaders/fade.wesl");
