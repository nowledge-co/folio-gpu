use std::path::Path;

use serde::{Deserialize, Serialize};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::raw::TableProvider;
use skrifa::{FontRef, GlyphId, MetadataProvider};
use thiserror::Error;

use crate::band::{build_bands, BandGlyph};
use crate::cubic::{cubic_to_quadratics, line_to_quadratic, Point2, QuadCurve};

#[derive(Debug, Error)]
pub enum PrepError {
    #[error("failed to read font file {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse OpenType font: {0}")]
    FontParse(String),
    #[error("character '{0}' (U+{1:04X}) has no glyph in font")]
    MissingGlyph(char, u32),
    #[error("glyph {0} has no scalable outline")]
    MissingOutline(u32),
    #[error("failed to draw outline for glyph {0}: {1}")]
    OutlineDraw(u32, String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutlineFormat {
    TrueTypeGlyf,
    OpenTypeCff,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OutlineCommand {
    MoveTo(Point2),
    LineTo(Point2),
    QuadTo(Point2, Point2),
    CurveTo(Point2, Point2, Point2),
    Close,
}

/// Extracted glyph outline in normalized em-space (1.0 = 1 em, Y-up).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlyphOutline {
    pub ch: char,
    pub glyph_id: u32,
    pub units_per_em: u16,
    pub advance_em: f32,
    pub format: OutlineFormat,
    /// Raw commands preserving cubic Bézier curves (used for exact CPU golden rasterization).
    pub commands: Vec<OutlineCommand>,
    /// Count of original cubic segments (non-zero for CFF `.otf` fonts).
    pub cubic_count: usize,
    /// Bounding box in em-space derived from converted quadratic control points.
    pub bbox_min: [f32; 2],
    pub bbox_max: [f32; 2],
}

/// Selected constants from the OpenType `MATH` table (normalized to em-space).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MathMetrics {
    pub axis_height_em: f32,
    pub fraction_rule_thickness_em: f32,
    pub fraction_numerator_shift_up_em: f32,
    pub fraction_denominator_shift_down_em: f32,
    pub radical_rule_thickness_em: f32,
    pub radical_vertical_gap_em: f32,
}

pub struct FontAsset {
    pub name: String,
    data: Vec<u8>,
}

impl FontAsset {
    pub fn from_file(name: impl Into<String>, path: impl AsRef<Path>) -> Result<Self, PrepError> {
        let p = path.as_ref();
        let data = std::fs::read(p).map_err(|source| PrepError::Io {
            path: p.display().to_string(),
            source,
        })?;
        // Validate eagerly
        FontRef::new(&data).map_err(|e| PrepError::FontParse(e.to_string()))?;
        Ok(Self {
            name: name.into(),
            data,
        })
    }

    pub fn font_ref(&self) -> Result<FontRef<'_>, PrepError> {
        FontRef::new(&self.data).map_err(|e| PrepError::FontParse(e.to_string()))
    }

    pub fn outline_format(&self) -> Result<OutlineFormat, PrepError> {
        let f = self.font_ref()?;
        if f.cff().is_ok() || f.cff2().is_ok() {
            Ok(OutlineFormat::OpenTypeCff)
        } else {
            Ok(OutlineFormat::TrueTypeGlyf)
        }
    }

    pub fn units_per_em(&self) -> Result<u16, PrepError> {
        let f = self.font_ref()?;
        Ok(f.head()
            .map_err(|e| PrepError::FontParse(e.to_string()))?
            .units_per_em())
    }

    /// Extract OpenType `MATH` table constants normalized to em-space if present.
    pub fn math_metrics(&self) -> Result<Option<MathMetrics>, PrepError> {
        let f = self.font_ref()?;
        let upem = f
            .head()
            .map_err(|e| PrepError::FontParse(e.to_string()))?
            .units_per_em() as f32;
        let Ok(math) = f.math() else {
            return Ok(None);
        };
        let Ok(c) = math.math_constants() else {
            return Ok(None);
        };
        Ok(Some(MathMetrics {
            axis_height_em: c.axis_height().value().to_i16() as f32 / upem,
            fraction_rule_thickness_em: c.fraction_rule_thickness().value().to_i16() as f32 / upem,
            fraction_numerator_shift_up_em: c.fraction_numerator_shift_up().value().to_i16() as f32
                / upem,
            fraction_denominator_shift_down_em: c
                .fraction_denominator_shift_down()
                .value()
                .to_i16() as f32
                / upem,
            radical_rule_thickness_em: c.radical_rule_thickness().value().to_i16() as f32 / upem,
            radical_vertical_gap_em: c.radical_vertical_gap().value().to_i16() as f32 / upem,
        }))
    }

    /// Extract the raw em-space outline for a Unicode character.
    pub fn extract_glyph(&self, ch: char) -> Result<GlyphOutline, PrepError> {
        let f = self.font_ref()?;
        let upem = f
            .head()
            .map_err(|e| PrepError::FontParse(e.to_string()))?
            .units_per_em();
        let inv_upem = 1.0 / (upem as f32);
        let format = self.outline_format()?;

        let glyph_id: GlyphId = f
            .charmap()
            .map(ch)
            .ok_or(PrepError::MissingGlyph(ch, ch as u32))?;
        let gid_u32 = glyph_id.to_u32();

        let advance_em = f
            .glyph_metrics(Size::unscaled(), LocationRef::default())
            .advance_width(glyph_id)
            .unwrap_or(0.0)
            * inv_upem;

        let outlines = f.outline_glyphs();
        let mut pen = EmSpacePen {
            inv_upem,
            commands: Vec::new(),
            cubic_count: 0,
            min_x: f32::INFINITY,
            min_y: f32::INFINITY,
            max_x: f32::NEG_INFINITY,
            max_y: f32::NEG_INFINITY,
        };

        if let Some(outline) = outlines.get(glyph_id) {
            outline
                .draw(
                    DrawSettings::unhinted(Size::unscaled(), LocationRef::default()),
                    &mut pen,
                )
                .map_err(|e| PrepError::OutlineDraw(gid_u32, e.to_string()))?;
        }

        let (bbox_min, bbox_max) = if pen.min_x.is_finite() {
            ([pen.min_x, pen.min_y], [pen.max_x, pen.max_y])
        } else {
            ([0.0, 0.0], [0.0, 0.0])
        };

        Ok(GlyphOutline {
            ch,
            glyph_id: gid_u32,
            units_per_em: upem,
            advance_em,
            format,
            commands: pen.commands,
            cubic_count: pen.cubic_count,
            bbox_min,
            bbox_max,
        })
    }
}

impl GlyphOutline {
    /// Convert all line, quadratic, and cubic commands into a flat list of quadratic Bézier curves.
    pub fn to_quadratics(&self, cubic_tolerance_em: f32) -> Vec<QuadCurve> {
        let mut quads = Vec::new();
        let mut start = Point2::new(0.0, 0.0);
        let mut cur = Point2::new(0.0, 0.0);
        let mut has_contour = false;

        for &cmd in &self.commands {
            match cmd {
                OutlineCommand::MoveTo(p) => {
                    if has_contour && cur.sub(start).hypot() > 1e-6 {
                        quads.push(line_to_quadratic(cur, start));
                    }
                    start = p;
                    cur = p;
                    has_contour = true;
                }
                OutlineCommand::LineTo(p) => {
                    if p.sub(cur).hypot() > 1e-7 {
                        quads.push(line_to_quadratic(cur, p));
                        cur = p;
                    }
                }
                OutlineCommand::QuadTo(c, p) => {
                    if p.sub(cur).hypot() > 1e-7 || c.sub(cur).hypot() > 1e-7 {
                        quads.push(QuadCurve::new(cur, c, p));
                        cur = p;
                    }
                }
                OutlineCommand::CurveTo(c1, c2, p) => {
                    if p.sub(cur).hypot() > 1e-7
                        || c1.sub(cur).hypot() > 1e-7
                        || c2.sub(cur).hypot() > 1e-7
                    {
                        cubic_to_quadratics(cur, c1, c2, p, cubic_tolerance_em, &mut quads);
                        cur = p;
                    }
                }
                OutlineCommand::Close => {
                    if has_contour && cur.sub(start).hypot() > 1e-6 {
                        quads.push(line_to_quadratic(cur, start));
                    }
                    cur = start;
                    has_contour = false;
                }
            }
        }
        if has_contour && cur.sub(start).hypot() > 1e-6 {
            quads.push(line_to_quadratic(cur, start));
        }

        quads
    }

    /// Convert to quadratics and build horizontal & vertical Slug acceleration bands.
    pub fn build_slug_bands(
        &self,
        cubic_tolerance_em: f32,
        h_bands: u32,
        v_bands: u32,
    ) -> BandGlyph {
        let quads = self.to_quadratics(cubic_tolerance_em);
        build_bands(self.glyph_id, quads, h_bands, v_bands)
    }
}

struct EmSpacePen {
    inv_upem: f32,
    commands: Vec<OutlineCommand>,
    cubic_count: usize,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
}

impl EmSpacePen {
    #[inline]
    fn pt(&mut self, x: f32, y: f32) -> Point2 {
        let p = Point2::new(x * self.inv_upem, y * self.inv_upem);
        self.min_x = self.min_x.min(p.x);
        self.min_y = self.min_y.min(p.y);
        self.max_x = self.max_x.max(p.x);
        self.max_y = self.max_y.max(p.y);
        p
    }
}

impl OutlinePen for EmSpacePen {
    fn move_to(&mut self, x: f32, y: f32) {
        let p = self.pt(x, y);
        self.commands.push(OutlineCommand::MoveTo(p));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.pt(x, y);
        self.commands.push(OutlineCommand::LineTo(p));
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        let c = self.pt(cx0, cy0);
        let p = self.pt(x, y);
        self.commands.push(OutlineCommand::QuadTo(c, p));
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.cubic_count += 1;
        let c1 = self.pt(cx0, cy0);
        let c2 = self.pt(cx1, cy1);
        let p = self.pt(x, y);
        self.commands.push(OutlineCommand::CurveTo(c1, c2, p));
    }

    fn close(&mut self) {
        self.commands.push(OutlineCommand::Close);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_font(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fonts")
            .join(name)
    }

    #[test]
    fn extracts_cff_cubic_outlines_for_dense_cjk_glyphs() {
        let path = repo_font("NotoSerifCJKsc-Regular.otf");
        if !path.exists() {
            return;
        }
        let font = FontAsset::from_file("noto-serif-cjk", &path).expect("load CJK OTF");
        assert_eq!(font.outline_format().unwrap(), OutlineFormat::OpenTypeCff);

        let outline = font.extract_glyph('鬱').expect("extract 鬱");
        assert!(outline.cubic_count > 50, "expected dense CFF cubics for 鬱");
        let bands = outline.build_slug_bands(5e-4, 16, 16);
        assert!(
            bands.curves.len() > outline.cubic_count,
            "subdivided quadratics should expand CFF cubics"
        );
    }

    #[test]
    fn reads_opentype_math_table_constants_from_stix_two_math() {
        let path = repo_font("STIXTwoMath-Regular.otf");
        if !path.exists() {
            return;
        }
        let font = FontAsset::from_file("stix-math", &path).expect("load STIXTwoMath");
        let math = font
            .math_metrics()
            .expect("parse MATH")
            .expect("STIXTwoMath must contain OpenType MATH table");

        // Standard OpenType MATH invariants for STIX Two Math (axis ~0.25em, rule ~0.068em)
        assert!(
            (0.20..=0.35).contains(&math.axis_height_em),
            "unexpected axis_height_em: {}",
            math.axis_height_em
        );
        assert!(
            (0.03..=0.12).contains(&math.fraction_rule_thickness_em),
            "unexpected fraction_rule_thickness_em: {}",
            math.fraction_rule_thickness_em
        );
        assert!(
            (0.03..=0.12).contains(&math.radical_rule_thickness_em),
            "unexpected radical_rule_thickness_em: {}",
            math.radical_rule_thickness_em
        );
    }
}
