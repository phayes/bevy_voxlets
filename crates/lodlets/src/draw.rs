//! Draws models as meshlets, voxels and far meshes with any wgpu renderer.
//!
//! Load models with a [`Loader`]. Each frame, call [`Renderer::collect`] and update
//! [`Renderer::groups`] once. For every camera, call [`Renderer::prepare`] and then
//! [`Renderer::record`].
use lodlets_core::{gpu, ids, view};
use meshlets::{draw, hidden, meshes, plan};
use voxlets::draw as voxels;

mod atlas;
mod frame;
mod groups;
mod handoff;
mod load;
mod model;
mod report;
mod shadow;

pub use frame::{
    Bindings, Canvas, Counts, Frame, FrameSettings, FrameView, Look, Object, Renderer,
};
pub use groups::{FarGroup, FarTotals, Groups, Member, Update};
pub use load::{Loader, Loading, Source};
pub use model::{DrawModel, Pipelines, Programs, sampler};
pub use report::Totals;
pub use shadow::Layer;
