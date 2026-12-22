pub mod metrics;
pub mod raster;
pub mod visual;

pub use metrics::{compare_gray, DiffMetrics};
pub use raster::{rasterize_glyphs_ssaa, PlacedOutline, RasterConfig, RasterError};
pub use visual::write_triptych_png;
