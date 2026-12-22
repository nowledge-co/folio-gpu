use serde::{Deserialize, Serialize};

use crate::font::{FontAsset, MathMetrics, PrepError};

/// Options controlling W3C CLREQ bilingual CJK/Latin optical typography rules.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClreqOptions {
    /// Extra elastic space inserted between CJK ideographs and Latin/ASCII digits (default 0.25 em).
    pub autospace_em: f32,
    /// Compression applied between consecutive full-width opening/closing punctuation marks (default 0.5 em).
    pub punctuation_compression_em: f32,
    /// Optical margin hang for a line beginning with a full-width opening bracket (default 0.5 em).
    pub optical_margin_hang_em: f32,
}

impl Default for ClreqOptions {
    fn default() -> Self {
        Self {
            autospace_em: 0.25,
            punctuation_compression_em: 0.5,
            optical_margin_hang_em: 0.5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PositionedGlyph {
    pub ch: char,
    pub x_em: f32,
    pub y_em: f32,
    pub scale: f32,
    pub advance_em: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayoutLine {
    pub glyphs: Vec<PositionedGlyph>,
    pub total_advance_em: f32,
    pub hanging_indent_em: f32,
    pub autospace_insertions: usize,
    pub punctuation_compressions: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptClass {
    CjkIdeograph,
    LatinOrDigit,
    FullwidthOpen,
    FullwidthClose,
    FullwidthCommaStop,
    Space,
    Other,
}

fn classify_char(ch: char) -> ScriptClass {
    match ch {
        '「' | '『' | '（' | '《' | '〈' | '【' | '〔' | '｛' | '［' | '“' | '‘' => {
            ScriptClass::FullwidthOpen
        }
        '」' | '』' | '）' | '》' | '〉' | '】' | '〕' | '｝' | '］' | '”' | '’' => {
            ScriptClass::FullwidthClose
        }
        '。' | '，' | '、' | '！' | '？' | '；' | '：' => ScriptClass::FullwidthCommaStop,
        c if c.is_whitespace() => ScriptClass::Space,
        c if c.is_ascii_alphanumeric() => ScriptClass::LatinOrDigit,
        c if matches!(c as u32,
            0x3040..=0x30FF |
            0x3400..=0x4DBF |
            0x4E00..=0x9FFF |
            0xAC00..=0xD7AF |
            0xF900..=0xFAFF
        ) =>
        {
            ScriptClass::CjkIdeograph
        }
        _ => ScriptClass::Other,
    }
}

/// Lay out a single bilingual line applying W3C CLREQ rules:
/// 1. Optical hanging margin (`-0.5em`) if the line opens with a full-width opening bracket.
/// 2. Consecutive full-width punctuation compression (`-0.5em` on adjacent open+open,
///    close+close, close+open, or stop+close pairs).
/// 3. Automatic CJK <-> Latin/digit elastic spacing (`+0.25em`).
pub fn layout_clreq_line(
    text: &str,
    font: &FontAsset,
    options: ClreqOptions,
) -> Result<LayoutLine, PrepError> {
    let mut glyphs = Vec::new();
    let mut cursor_x = 0.0f32;
    let mut hanging_indent_em = 0.0f32;
    let mut autospace_insertions = 0usize;
    let mut punctuation_compressions = 0usize;
    let mut prev_class: Option<ScriptClass> = None;

    for (idx, ch) in text.chars().enumerate() {
        let cls = classify_char(ch);
        let outline = font.extract_glyph(ch)?;

        if idx == 0 && cls == ScriptClass::FullwidthOpen {
            hanging_indent_em = -options.optical_margin_hang_em;
            cursor_x += hanging_indent_em;
        }

        if let Some(prev) = prev_class {
            let needs_autospace = matches!(
                (prev, cls),
                (ScriptClass::CjkIdeograph, ScriptClass::LatinOrDigit)
                    | (ScriptClass::LatinOrDigit, ScriptClass::CjkIdeograph)
            );
            if needs_autospace {
                cursor_x += options.autospace_em;
                autospace_insertions += 1;
            }

            let needs_compress = matches!(
                (prev, cls),
                (ScriptClass::FullwidthOpen, ScriptClass::FullwidthOpen)
                    | (ScriptClass::FullwidthClose, ScriptClass::FullwidthClose)
                    | (ScriptClass::FullwidthClose, ScriptClass::FullwidthOpen)
                    | (
                        ScriptClass::FullwidthCommaStop,
                        ScriptClass::FullwidthClose
                    )
                    | (ScriptClass::FullwidthCommaStop, ScriptClass::FullwidthOpen)
            );
            if needs_compress {
                cursor_x -= options.punctuation_compression_em;
                punctuation_compressions += 1;
            }
        }

        glyphs.push(PositionedGlyph {
            ch,
            x_em: cursor_x,
            y_em: 0.0,
            scale: 1.0,
            advance_em: outline.advance_em,
        });
        cursor_x += outline.advance_em;
        prev_class = Some(cls);
    }

    Ok(LayoutLine {
        glyphs,
        total_advance_em: cursor_x,
        hanging_indent_em,
        autospace_insertions,
        punctuation_compressions,
    })
}

/// Simple OpenType `MATH`-driven fraction box layout for baseline/axis conformance checks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MathFractionLayout {
    pub glyphs: Vec<PositionedGlyph>,
    pub rule_min_x_em: f32,
    pub rule_max_x_em: f32,
    pub rule_y_em: f32,
    pub rule_thickness_em: f32,
    pub total_advance_em: f32,
}

/// Lay out a math expression of the form `<prefix> (num / den)` aligned to the OpenType `MATH`
/// axis height and fraction shift metrics.
pub fn layout_math_fraction(
    prefix: &str,
    numerator: &str,
    denominator: &str,
    math_font: &FontAsset,
    metrics: MathMetrics,
) -> Result<MathFractionLayout, PrepError> {
    let mut glyphs = Vec::new();
    let mut cursor_x = 0.0f32;

    for ch in prefix.chars() {
        let g = math_font.extract_glyph(ch)?;
        glyphs.push(PositionedGlyph {
            ch,
            x_em: cursor_x,
            y_em: 0.0,
            scale: 1.0,
            advance_em: g.advance_em,
        });
        cursor_x += g.advance_em;
    }

    let script_scale = 0.72f32;
    let frac_pad_x = 0.12f32;
    cursor_x += frac_pad_x;

    let mut num_glyphs = Vec::new();
    let mut num_w = 0.0f32;
    for ch in numerator.chars() {
        let g = math_font.extract_glyph(ch)?;
        let adv = g.advance_em * script_scale;
        num_glyphs.push((ch, num_w, adv));
        num_w += adv;
    }

    let mut den_glyphs = Vec::new();
    let mut den_w = 0.0f32;
    for ch in denominator.chars() {
        let g = math_font.extract_glyph(ch)?;
        let adv = g.advance_em * script_scale;
        den_glyphs.push((ch, den_w, adv));
        den_w += adv;
    }

    let box_w = num_w.max(den_w);
    let num_x0 = cursor_x + (box_w - num_w) * 0.5;
    let den_x0 = cursor_x + (box_w - den_w) * 0.5;

    for (ch, dx, adv) in num_glyphs {
        glyphs.push(PositionedGlyph {
            ch,
            x_em: num_x0 + dx,
            y_em: metrics.fraction_numerator_shift_up_em,
            scale: script_scale,
            advance_em: adv,
        });
    }

    for (ch, dx, adv) in den_glyphs {
        glyphs.push(PositionedGlyph {
            ch,
            x_em: den_x0 + dx,
            y_em: -metrics.fraction_denominator_shift_down_em,
            scale: script_scale,
            advance_em: adv,
        });
    }

    let rule_min_x_em = cursor_x;
    let rule_max_x_em = cursor_x + box_w;
    let total_advance_em = rule_max_x_em + frac_pad_x;

    Ok(MathFractionLayout {
        glyphs,
        rule_min_x_em,
        rule_max_x_em,
        rule_y_em: metrics.axis_height_em,
        rule_thickness_em: metrics.fraction_rule_thickness_em,
        total_advance_em,
    })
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
    fn clreq_applies_hanging_margin_compression_and_autospace() {
        let path = repo_font("NotoSerifCJKsc-Regular.otf");
        if !path.exists() {
            return;
        }
        let font = FontAsset::from_file("noto-serif-cjk", &path).unwrap();
        let line = layout_clreq_line("「『中西文120fps挤压』」", &font, ClreqOptions::default())
            .expect("layout clreq");

        assert!((line.hanging_indent_em - (-0.5)).abs() < 1e-6);
        assert_eq!(
            line.autospace_insertions, 2,
            "expected autospace on 文->1 and s->挤"
        );
        assert_eq!(
            line.punctuation_compressions, 2,
            "expected compression on 「->『 and 』->」"
        );
        // Second opening bracket `『` must sit 0.5em after `「` (compressed from 1.0em)
        let dx_open = line.glyphs[1].x_em - line.glyphs[0].x_em;
        assert!(
            (dx_open - 0.5).abs() < 1e-3,
            "expected compressed opening pair dx=0.5em, got {dx_open}"
        );
    }
}
