use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum VisualError {
    #[error("failed to write png {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("png encoding error: {0}")]
    Encode(String),
}

/// Write a side-by-side 3-panel magnified visual-diff PNG suitable for human inspection
/// or direct multimodal model input:
/// `[ CPU Golden Reference | GPU Slug Output | 8x Amplified Signed Error Heatmap ]`
///
/// In the diff panel:
/// - Black = exact match
/// - Red   = GPU over-coverage (`actual > golden`, e.g. over-dilation or stray sparkle)
/// - Cyan  = GPU under-coverage (`actual < golden`, e.g. pixel dropout or missing stroke)
pub fn write_triptych_png(
    path: impl AsRef<Path>,
    width: u32,
    height: u32,
    golden: &[u8],
    actual: &[u8],
    zoom: u32,
) -> Result<(), VisualError> {
    let zoom = zoom.max(1);
    let pad = 4u32;
    let panel_w = width * zoom;
    let panel_h = height * zoom;
    let out_w = panel_w * 3 + pad * 2;
    let out_h = panel_h;

    let mut rgb = vec![32u8; (out_w * out_h * 3) as usize];

    for py in 0..height {
        for px in 0..width {
            let idx = (py * width + px) as usize;
            let g = golden[idx];
            let a = actual[idx];
            let signed = a as i32 - g as i32;
            let amp = (signed.unsigned_abs() * 8).min(255) as u8;
            let (dr, dg, db) = if signed > 0 {
                (amp, (amp / 6), (amp / 6))
            } else if signed < 0 {
                ((amp / 6), amp, amp)
            } else {
                (0, 0, 0)
            };

            for zy in 0..zoom {
                let oy = py * zoom + zy;
                for zx in 0..zoom {
                    let ox0 = px * zoom + zx;
                    let ox1 = panel_w + pad + ox0;
                    let ox2 = (panel_w + pad) * 2 + ox0;

                    set_rgb(&mut rgb, out_w, ox0, oy, g, g, g);
                    set_rgb(&mut rgb, out_w, ox1, oy, a, a, a);
                    set_rgb(&mut rgb, out_w, ox2, oy, dr, dg, db);
                }
            }
        }
    }

    let p = path.as_ref();
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).map_err(|source| VisualError::Io {
            path: p.display().to_string(),
            source,
        })?;
    }
    let file = File::create(p).map_err(|source| VisualError::Io {
        path: p.display().to_string(),
        source,
    })?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), out_w, out_h);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| VisualError::Encode(e.to_string()))?;
    writer
        .write_image_data(&rgb)
        .map_err(|e| VisualError::Encode(e.to_string()))?;

    Ok(())
}

#[inline]
fn set_rgb(buf: &mut [u8], stride: u32, x: u32, y: u32, r: u8, g: u8, b: u8) {
    let off = ((y * stride + x) * 3) as usize;
    buf[off] = r;
    buf[off + 1] = g;
    buf[off + 2] = b;
}
