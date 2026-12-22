use serde::{Deserialize, Serialize};

use crate::cubic::QuadCurve;

/// Inclusive-exclusive slice into the flat band-curve index buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BandRange {
    pub offset: u32,
    pub count: u32,
}

/// Band-partitioned glyph ready for Slug GPU upload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandGlyph {
    pub glyph_id: u32,
    pub bbox_min: [f32; 2],
    pub bbox_max: [f32; 2],
    pub h_band_count: u32,
    pub v_band_count: u32,
    /// Flat quadratic curve array for this glyph (indices in bands are local to this slice
    /// until packed into `PackedFontBuffer`).
    pub curves: Vec<QuadCurve>,
    /// Horizontal bands dividing `[bbox_min[1], bbox_max[1]]`.
    /// Each band's curve indices are sorted by `max_x` descending for early exit.
    pub h_bands: Vec<BandRange>,
    pub h_band_indices: Vec<u32>,
    /// Vertical bands dividing `[bbox_min[0], bbox_max[0]]`.
    /// Each band's curve indices are sorted by `max_y` descending for early exit.
    pub v_bands: Vec<BandRange>,
    pub v_band_indices: Vec<u32>,
}

/// Multi-glyph packed buffer layout ready to upload to GPU storage buffers.
#[derive(Debug, Clone, Default)]
pub struct PackedFontBuffer {
    pub glyphs: Vec<PackedGlyphHeader>,
    pub curves: Vec<QuadCurve>,
    pub h_bands: Vec<BandRange>,
    pub h_indices: Vec<u32>,
    pub v_bands: Vec<BandRange>,
    pub v_indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PackedGlyphHeader {
    pub bbox_min: [f32; 2],
    pub bbox_max: [f32; 2],
    pub curve_offset: u32,
    pub curve_count: u32,
    pub h_band_offset: u32,
    pub h_band_count: u32,
    pub v_band_offset: u32,
    pub v_band_count: u32,
}

impl PackedFontBuffer {
    pub fn push_glyph(&mut self, glyph: &BandGlyph) -> u32 {
        let index = self.glyphs.len() as u32;
        let curve_offset = self.curves.len() as u32;
        let h_band_offset = self.h_bands.len() as u32;
        let h_idx_base = self.h_indices.len() as u32;
        let v_band_offset = self.v_bands.len() as u32;
        let v_idx_base = self.v_indices.len() as u32;

        self.curves.extend_from_slice(&glyph.curves);

        for range in &glyph.h_bands {
            self.h_bands.push(BandRange {
                offset: h_idx_base + range.offset,
                count: range.count,
            });
        }
        self.h_indices
            .extend(glyph.h_band_indices.iter().map(|&i| curve_offset + i));

        for range in &glyph.v_bands {
            self.v_bands.push(BandRange {
                offset: v_idx_base + range.offset,
                count: range.count,
            });
        }
        self.v_indices
            .extend(glyph.v_band_indices.iter().map(|&i| curve_offset + i));

        self.glyphs.push(PackedGlyphHeader {
            bbox_min: glyph.bbox_min,
            bbox_max: glyph.bbox_max,
            curve_offset,
            curve_count: glyph.curves.len() as u32,
            h_band_offset,
            h_band_count: glyph.h_band_count,
            v_band_offset,
            v_band_count: glyph.v_band_count,
        });
        index
    }
}

/// Partition quadratic Bézier curves into Slug horizontal & vertical acceleration bands.
///
/// - Purely horizontal curves are omitted from horizontal bands (they cannot cross a
///   horizontal ray transversely and avoid `0/0` degeneracies), while still included in
///   vertical bands.
/// - Purely vertical curves are omitted from vertical bands while included in horizontal bands.
/// - Curves inside each horizontal band are sorted by `max_x` descending so the fragment
///   shader can early-break once `curve.max_x < sample.x - half_pixel`.
/// - Curves inside each vertical band are sorted by `max_y` descending symmetrically.
pub fn build_bands(
    glyph_id: u32,
    curves: Vec<QuadCurve>,
    h_band_count: u32,
    v_band_count: u32,
) -> BandGlyph {
    let h_band_count = h_band_count.max(1);
    let v_band_count = v_band_count.max(1);

    if curves.is_empty() {
        return BandGlyph {
            glyph_id,
            bbox_min: [0.0, 0.0],
            bbox_max: [0.0, 0.0],
            h_band_count,
            v_band_count,
            curves,
            h_bands: vec![BandRange { offset: 0, count: 0 }; h_band_count as usize],
            h_band_indices: Vec::new(),
            v_bands: vec![BandRange { offset: 0, count: 0 }; v_band_count as usize],
            v_band_indices: Vec::new(),
        };
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for c in &curves {
        min_x = min_x.min(c.min_x());
        min_y = min_y.min(c.min_y());
        max_x = max_x.max(c.max_x());
        max_y = max_y.max(c.max_y());
    }

    // Small guard margin in em units so boundary curves never fall outside band clamping.
    let eps = 1e-6f32;
    let width = (max_x - min_x).max(eps);
    let height = (max_y - min_y).max(eps);

    let mut h_buckets: Vec<Vec<u32>> = vec![Vec::new(); h_band_count as usize];
    let mut v_buckets: Vec<Vec<u32>> = vec![Vec::new(); v_band_count as usize];

    for (idx, c) in curves.iter().enumerate() {
        let idx_u32 = idx as u32;

        if !c.is_horizontal(1e-7) {
            let y0 = ((c.min_y() - min_y) / height * h_band_count as f32).floor() as i32;
            let y1 = ((c.max_y() - min_y) / height * h_band_count as f32).floor() as i32;
            let lo = y0.clamp(0, h_band_count as i32 - 1) as usize;
            let hi = y1.clamp(0, h_band_count as i32 - 1) as usize;
            // Include band boundary neighbors conservatively when touching a split plane
            let hi_pad = if (c.max_y() - min_y) >= 0.0 && hi < h_band_count as usize - 1 {
                let split_y = min_y + (hi as f32 + 1.0) * height / h_band_count as f32;
                if (c.max_y() - split_y).abs() <= eps {
                    hi + 1
                } else {
                    hi
                }
            } else {
                hi
            };
            let lo_pad = if lo > 0 {
                let split_y = min_y + (lo as f32) * height / h_band_count as f32;
                if (c.min_y() - split_y).abs() <= eps {
                    lo - 1
                } else {
                    lo
                }
            } else {
                lo
            };
            for bucket in &mut h_buckets[lo_pad..=hi_pad] {
                bucket.push(idx_u32);
            }
        }

        if !c.is_vertical(1e-7) {
            let x0 = ((c.min_x() - min_x) / width * v_band_count as f32).floor() as i32;
            let x1 = ((c.max_x() - min_x) / width * v_band_count as f32).floor() as i32;
            let lo = x0.clamp(0, v_band_count as i32 - 1) as usize;
            let hi = x1.clamp(0, v_band_count as i32 - 1) as usize;
            let hi_pad = if hi < v_band_count as usize - 1 {
                let split_x = min_x + (hi as f32 + 1.0) * width / v_band_count as f32;
                if (c.max_x() - split_x).abs() <= eps {
                    hi + 1
                } else {
                    hi
                }
            } else {
                hi
            };
            let lo_pad = if lo > 0 {
                let split_x = min_x + (lo as f32) * width / v_band_count as f32;
                if (c.min_x() - split_x).abs() <= eps {
                    lo - 1
                } else {
                    lo
                }
            } else {
                lo
            };
            for bucket in &mut v_buckets[lo_pad..=hi_pad] {
                bucket.push(idx_u32);
            }
        }
    }

    let mut h_bands = Vec::with_capacity(h_band_count as usize);
    let mut h_band_indices = Vec::new();
    for mut bucket in h_buckets {
        bucket.sort_by(|&a, &b| {
            curves[b as usize]
                .max_x()
                .total_cmp(&curves[a as usize].max_x())
        });
        let offset = h_band_indices.len() as u32;
        let count = bucket.len() as u32;
        h_band_indices.extend(bucket);
        h_bands.push(BandRange { offset, count });
    }

    let mut v_bands = Vec::with_capacity(v_band_count as usize);
    let mut v_band_indices = Vec::new();
    for mut bucket in v_buckets {
        bucket.sort_by(|&a, &b| {
            curves[b as usize]
                .max_y()
                .total_cmp(&curves[a as usize].max_y())
        });
        let offset = v_band_indices.len() as u32;
        let count = bucket.len() as u32;
        v_band_indices.extend(bucket);
        v_bands.push(BandRange { offset, count });
    }

    BandGlyph {
        glyph_id,
        bbox_min: [min_x, min_y],
        bbox_max: [max_x, max_y],
        h_band_count,
        v_band_count,
        curves,
        h_bands,
        h_band_indices,
        v_bands,
        v_band_indices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubic::{line_to_quadratic, Point2};

    fn unit_square_curves() -> Vec<QuadCurve> {
        let p00 = Point2::new(0.0, 0.0);
        let p10 = Point2::new(1.0, 0.0);
        let p11 = Point2::new(1.0, 1.0);
        let p01 = Point2::new(0.0, 1.0);
        vec![
            line_to_quadratic(p00, p10), // 0: bottom (horizontal)
            line_to_quadratic(p10, p11), // 1: right (vertical, max_x = 1)
            line_to_quadratic(p11, p01), // 2: top (horizontal)
            line_to_quadratic(p01, p00), // 3: left (vertical, max_x = 0)
        ]
    }

    #[test]
    fn unit_square_omits_degenerate_axis_segments_and_sorts_descending() {
        let bg = build_bands(1, unit_square_curves(), 4, 4);

        // Horizontal bands must contain only the vertical edges (1 and 3), sorted max_x desc => [1, 3]
        for b in &bg.h_bands {
            let slice = &bg.h_band_indices[b.offset as usize..(b.offset + b.count) as usize];
            assert_eq!(slice, &[1, 3]);
        }

        // Vertical bands must contain only the horizontal edges (2 and 0), sorted max_y desc => [2, 0]
        for b in &bg.v_bands {
            let slice = &bg.v_band_indices[b.offset as usize..(b.offset + b.count) as usize];
            assert_eq!(slice, &[2, 0]);
        }
    }

    #[test]
    fn packed_font_buffer_relocates_curve_and_band_offsets() {
        let g0 = build_bands(10, unit_square_curves(), 2, 2);
        let g1 = build_bands(20, unit_square_curves(), 2, 2);
        let mut buf = PackedFontBuffer::default();
        let i0 = buf.push_glyph(&g0);
        let i1 = buf.push_glyph(&g1);
        assert_eq!(i0, 0);
        assert_eq!(i1, 1);

        let h1 = buf.glyphs[1];
        assert_eq!(h1.curve_offset, 4);
        assert_eq!(h1.h_band_offset, 2);
        let r = buf.h_bands[h1.h_band_offset as usize];
        let indices = &buf.h_indices[r.offset as usize..(r.offset + r.count) as usize];
        // Second glyph's curve indices must be shifted by +4 => [5, 7]
        assert_eq!(indices, &[5, 7]);
    }
}
