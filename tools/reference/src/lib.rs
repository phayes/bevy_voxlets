//! Shared CPU reference, captures and experimental voxel reconstructions.
pub mod analytic;
pub mod branch;
pub mod bvh;
pub mod capture;
pub mod film;
pub mod ray;
pub mod scene;
#[cfg(test)]
mod tests;
pub mod tree;
pub mod voxel;
