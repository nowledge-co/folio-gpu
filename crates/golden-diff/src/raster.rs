use curve_prep::{GlyphOutline, OutlineCommand};
use thiserror::Error;
use tiny_skia::{Color, FillRule, Paint, PathBuilder, Pixmap, Rect, Transform};

#[derive(Debug, Error)]
pub enum RasterError {
    #[error("invalid raster dimensions {width}x{height} at ssaa={ssaa}")]
    InvalidDimensions { width: u32, height: u32, ssaa: u32 },
}

#[derive(Debug, Clone, Copy)]
pub struct RasterConfig {
    pub width: u32,
    pub height: u32,
    /// Supersampling factor per axis (e.g. 8 => 64x area supersampling, 16 => 256x).
    pub ssaa_axis: u32,
}

pub struct PlacedOutline<'a> {
    pub outline: &'a GlyphOutline,
    /// Pixel-space position (Y-down) where em-space `(0, 0)` lands.
    pub origin_px: [f32; 2],
    /// Pixels per em (`ppem * scale`).
    pub ppem: f32,
}

/// Optional solid horizontal rule (e.g. math fraction bar / vinculum) in pixel-space.
#[derive(Debug, Clone, Copy)]
pub struct PixelRule {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

/// High-precision CPU golden reference rasterizer using `tiny-skia` at `ssaa_axis × ssaa_axis`
/// area supersampling (e.g. `ssaa_axis = 8` => 64x supersampling) followed by exact box-filter
/// downsampling to 8-bit linear coverage `[0..=255]`.
///
/// Renders exact original outlines (preserving CFF cubic Bézier curves directly without
/// quadratic approximation), giving an independent ground truth against both CFF subdivision
/// error and WGSL floating-point root/winding errors.
pub fn rasterize_glyphs_ssaa(
    config: RasterConfig,
    glyphs: &[PlacedOutline<'_>],
    rules: &[PixelRule],
) -> Result<Vec<u8>, RasterError> {
    let ssaa = config.ssaa_axis.max(1);
    let hi_w = config
        .width
        .checked_mul(ssaa)
        .ok_or(RasterError::InvalidDimensions {
            width: config.width,
            height: config.height,
            ssaa,
        })?;
    let hi_h = config
        .height
        .checked_mul(ssaa)
        .ok_or(RasterError::InvalidDimensions {
            width: config.width,
            height: config.height,
            ssaa,
        })?;

    let mut pixmap = Pixmap::new(hi_w, hi_h).ok_or(RasterError::InvalidDimensions {
        width: config.width,
        height: config.height,
        ssaa,
    })?;

    let mut paint = Paint::default();
    paint.set_color(Color::WHITE);
    paint.anti_alias = true;

    let ssaa_f = ssaa as f32;

    for placed in glyphs {
        if placed.outline.commands.is_empty() {
            continue;
        }
        let mut pb = PathBuilder::new();
        for &cmd in &placed.outline.commands {
            match cmd {
                OutlineCommand::MoveTo(p) => pb.move_to(p.x, p.y),
                OutlineCommand::LineTo(p) => pb.line_to(p.x, p.y),
                OutlineCommand::QuadTo(c, p) => pb.quad_to(c.x, c.y, p.x, p.y),
                OutlineCommand::CurveTo(c1, c2, p) => {
                    pb.cubic_to(c1.x, c1.y, c2.x, c2.y, p.x, p.y)
                }
                OutlineCommand::Close => pb.close(),
            }
        }
        if let Some(path) = pb.finish() {
            // Map em-space (Y-up) -> supersampled pixel-space (Y-down):
            //   x_hi = (em_x * ppem + origin_x) * ssaa
            //   y_hi = (-em_y * ppem + origin_y) * ssaa
            let transform = Transform::from_row(
                placed.ppem * ssaa_f,
                0.0,
                0.0,
                -placed.ppem * ssaa_f,
                placed.origin_px[0] * ssaa_f,
                placed.origin_px[1] * ssaa_f,
            );
            pixmap.fill_path(&path, &paint, FillRule::Winding, transform, None);
        }
    }

    for rule in rules {
        if let Some(rect) = Rect::from_ltrb(
            rule.x0 * ssaa_f,
            rule.y0 * ssaa_f,
            rule.x1 * ssaa_f,
            rule.y1 * ssaa_f,
        ) {
            pixmap.fill_rect(rect, &paint, Transform::identity(), None);
        }
    }

    // Exact box-filter downsample from (hi_w × hi_h) RGBA alpha channel to (width × height) u8.
    let data = pixmap.data();
    let samples = (ssaa * ssaa) as f32;
    let mut out = vec![0u8; (config.width * config.height) as usize];

    for py in 0..config.height {
        for px in 0..config.width {
            let mut sum = 0u32;
            let base_y = py * ssaa;
            let base_x = px * ssaa;
            for sy in 0..ssaa {
                let row_offset = ((base_y + sy) * hi_w + base_x) as usize * 4;
                for sx in 0..ssaa {
                    sum += data[row_offset + (sx as usize) * 4 + 3] as u32;
                }
            }
            let avg = (sum as f32 / samples).round().clamp(0.0, 255.0) as u8;
            out[(py * config.width + px) as usize] = avg;
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use curve_prep::{OutlineFormat, Point2};

    fn square_outline() -> GlyphOutline {
        GlyphOutline {
            ch: '■',
            glyph_id: 1,
            units_per_em: 1000,
            advance_em: 1.0,
            format: OutlineFormat::TrueTypeGlyf,
            commands: vec![
                OutlineCommand::MoveTo(Point2::new(0.0, 0.0)),
                OutlineCommand::LineTo(Point2::new(1.0, 0.0)),
                OutlineCommand::LineTo(Point2::new(1.0, 1.0)),
                OutlineCommand::LineTo(Point2::new(0.0, 1.0)),
                OutlineCommand::Close,
            ],
            cubic_count: 0,
            bbox_min: [0.0, 0.0],
            bbox_max: [1.0, 1.0],
        }
    }

    #[test]
    fn ssaa_rasterizer_produces_exact_interior_exterior_and_half_edge_coverage() {
        let sq = square_outline();
        // Map [0, 1] x [0, 1] em to [4.5, 14.5] x [4.0, 14.0] px (10x10 square, left edge splits px=4 in half)
        let img = rasterize_glyphs_ssaa(
            RasterConfig {
                width: 20,
                height: 20,
                ssaa_axis: 8, // 64x area SSAA
            },
            &[PlacedOutline {
                outline: &sq,
                origin_px: [4.5, 14.0],
                ppem: 10.0,
            }],
            &[],
        )
        .unwrap();

        // Strictly outside
        assert_eq!(img[0], 0);
        assert_eq!(img[19 * 20 + 19], 0);
        // Strictly inside (px=9, py=9)
        assert_eq!(img[9 * 20 + 9], 255);
        // Left edge pixel (px=4, py=9) covers [4.5, 5.0] => 50% coverage (~128)
        let half = img[9 * 20 + 4];
        assert!(
            (125..=131).contains(&half),
            "expected ~50% coverage on half-covered edge, got {half}"
        );
    }
}
