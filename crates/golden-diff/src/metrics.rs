use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiffMetrics {
    pub width: u32,
    pub height: u32,
    pub psnr_db: f64,
    pub mae: f64,
    pub max_abs_diff: u8,
    /// Isolated high-error spikes (>= 96/255, strictly above the 64/255 theoretical ceiling
    /// of 1D-vs-2D 90-degree corner integration) whose 8-neighborhood is clean (<= 24/255).
    /// Specifically catches Slug winding-number flips and quadratic root dropouts ("sparkles").
    pub sparkle_count: u32,
    /// Isolated medium-error pixels (48..96/255) with clean neighbors — typically 1D axial
    /// corner-quadrant aliasing on single-sample Slug baselines.
    pub corner_alias_pixels: u32,
    /// Total pixels with error >= 32 (noticeable structural/AA mismatch).
    pub gross_error_pixels: u32,
}

/// Compare two linear 8-bit grayscale coverage buffers (`golden` vs `actual`) of equal dimensions.
pub fn compare_gray(width: u32, height: u32, golden: &[u8], actual: &[u8]) -> DiffMetrics {
    let n = (width as usize) * (height as usize);
    assert_eq!(golden.len(), n, "golden buffer size mismatch");
    assert_eq!(actual.len(), n, "actual buffer size mismatch");

    let mut abs_diffs = vec![0u8; n];
    let mut sum_sq = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut max_abs_diff = 0u8;
    let mut gross_error_pixels = 0u32;

    for i in 0..n {
        let d = golden[i].abs_diff(actual[i]);
        abs_diffs[i] = d;
        max_abs_diff = max_abs_diff.max(d);
        if d >= 32 {
            gross_error_pixels += 1;
        }
        let df = d as f64;
        sum_abs += df;
        sum_sq += df * df;
    }

    let mse = if n > 0 { sum_sq / (n as f64) } else { 0.0 };
    let psnr_db = if mse <= 1e-12 {
        99.99
    } else {
        10.0 * ((255.0_f64 * 255.0_f64) / mse).log10()
    };
    let mae = if n > 0 { sum_abs / (n as f64) } else { 0.0 };

    // Isolated anomaly classifier:
    // - sparkle_count:       center_err >= 96 with >= 75% neighbors <= 24 (winding/root dropout)
    // - corner_alias_pixels: 48 <= center_err < 96 with >= 75% neighbors <= 24 (1D corner bias)
    let mut sparkle_count = 0u32;
    let mut corner_alias_pixels = 0u32;
    let w = width as i32;
    let h = height as i32;
    for y in 0..h {
        for x in 0..w {
            let center_err = abs_diffs[(y * w + x) as usize];
            if center_err < 48 {
                continue;
            }
            let mut clean_neighbors = 0u32;
            let mut total_neighbors = 0u32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx >= 0 && nx < w && ny >= 0 && ny < h {
                        total_neighbors += 1;
                        if abs_diffs[(ny * w + nx) as usize] <= 24 {
                            clean_neighbors += 1;
                        }
                    }
                }
            }
            if total_neighbors > 0 && clean_neighbors * 4 >= total_neighbors * 3 {
                if center_err >= 96 {
                    sparkle_count += 1;
                } else {
                    corner_alias_pixels += 1;
                }
            }
        }
    }

    DiffMetrics {
        width,
        height,
        psnr_db,
        mae,
        max_abs_diff,
        sparkle_count,
        corner_alias_pixels,
        gross_error_pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_images_yield_zero_diff_and_capped_psnr() {
        let img = vec![128u8; 16 * 16];
        let m = compare_gray(16, 16, &img, &img);
        assert_eq!(m.max_abs_diff, 0);
        assert_eq!(m.sparkle_count, 0);
        assert_eq!(m.corner_alias_pixels, 0);
        assert_eq!(m.gross_error_pixels, 0);
        assert!(m.psnr_db >= 99.0);
    }

    #[test]
    fn isolated_dropout_pixel_is_counted_as_one_sparkle() {
        let golden = vec![0u8; 16 * 16];
        let mut actual = golden.clone();
        actual[8 * 16 + 8] = 255; // single isolated winding-flip sparkle

        let m = compare_gray(16, 16, &golden, &actual);
        assert_eq!(m.sparkle_count, 1);
        assert_eq!(m.corner_alias_pixels, 0);
        assert_eq!(m.max_abs_diff, 255);
        assert_eq!(m.gross_error_pixels, 1);
    }

    #[test]
    fn corner_quadrant_bias_of_64_is_classified_separately_from_dropouts() {
        let golden = vec![64u8; 16 * 16];
        let mut actual = golden.clone();
        actual[8 * 16 + 8] = 128; // +64/255 = 0.25 1D-vs-2D corner error

        let m = compare_gray(16, 16, &golden, &actual);
        assert_eq!(m.sparkle_count, 0);
        assert_eq!(m.corner_alias_pixels, 1);
    }

    #[test]
    fn uniform_mild_edge_difference_does_not_trigger_false_sparkles() {
        let golden = vec![100u8; 16 * 16];
        let mut actual = golden.clone();
        for y in 0..16 {
            actual[y * 16 + 7] = 112;
        }
        let m = compare_gray(16, 16, &golden, &actual);
        assert_eq!(m.sparkle_count, 0);
        assert_eq!(m.corner_alias_pixels, 0);
        assert_eq!(m.max_abs_diff, 12);
    }
}
