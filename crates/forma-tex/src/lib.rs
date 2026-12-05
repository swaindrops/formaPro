//! forma-tex: opt-in texture baker for Forma.
//!
//! Bakes pixels over a part's UV atlas: procedural textures, blended box projection of an
//! image, ambient occlusion and high-to-low normal maps, written as RGBA8 PNGs with an
//! island margin. Pure std Rust; depends only on `forma-core` and `forma-lang`.
//!
//! Pipeline: [`raster::rasterize`] builds a per-texel G-buffer, the functions in [`bake`]
//! fill maps from it, and [`dilate::dilate`] extends chart borders. [`job::bake`] runs the
//! whole thing from one [`job::BakeJob`].

pub mod bake;
pub mod bvh;
pub mod core_bridge;
pub mod detmath;
pub mod dilate;
pub mod expr;
pub mod job;
pub mod procedural;
pub mod raster;

pub use bake::{
    AoSettings, BoxProjection, NormalBakeSettings, NormalBakeStats, NormalSpace, RgbaMap,
};
pub use bvh::TriBvh;
pub use core_bridge::Image;
pub use job::{assign_to_material, bake, ensure_uvs, BakeJob, BakeOutput, BaseColor};
pub use procedural::{ColorRamp, Modifier, Pattern, Procedural};
pub use raster::{rasterize, GBuffer, RasterStats, Texel};
