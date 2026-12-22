use std::collections::HashMap;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use curve_prep::{
    layout_clreq_line, layout_math_fraction, ClreqOptions, FontAsset, GlyphOutline,
    PackedFontBuffer,
};
use golden_diff::raster::PixelRule;
use golden_diff::{compare_gray, rasterize_glyphs_ssaa, write_triptych_png, DiffMetrics, PlacedOutline, RasterConfig};
use serde::{Deserialize, Serialize};
use slug_wgpu::renderer::rect_band_glyph;
use slug_wgpu::{BenchmarkTiming, GlyphInstance, SlugRenderer};

#[derive(Parser, Debug)]
#[command(name = "folio-bench", about = "Deterministic CJK + Math GPU Slug verification harness")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run the torture corpus: CPU 64x SSAA golden vs headless wgpu Slug, writing diff PNGs & report.json
    Eval {
        #[arg(long, default_value = "corpus/torture.toml")]
        corpus: PathBuf,
        #[arg(long, default_value = "fonts")]
        fonts_dir: PathBuf,
        #[arg(long, default_value = "artifacts")]
        out: PathBuf,
        /// Optional dynamic glyph dilation in pixels (default 0.0 = pure analytic Slug)
        #[arg(long, default_value_t = 0.0)]
        dilation_px: f32,
        /// Sub-pixel sampling grid axis (1 => 1x baseline, 2 => 4x 2x2 sub-box, 4 => 16x 4x4 sub-box)
        #[arg(long, default_value_t = 1)]
        grid_axis: u32,
        /// Optional substring filter to run only matching case IDs
        #[arg(long)]
        filter: Option<String>,
        /// Also run the 10,000-glyph 4K GPU frame-time benchmark
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        with_perf: bool,
        /// Exit non-zero if any torture case fails thresholds
        #[arg(long, default_value_t = false)]
        strict: bool,
    },
    /// Run only the 10,000-glyph 4K GPU frame-time benchmark
    Perf {
        #[arg(long, default_value = "fonts")]
        fonts_dir: PathBuf,
        #[arg(long, default_value_t = 10_000)]
        glyphs: usize,
        #[arg(long, default_value_t = 3840)]
        width: u32,
        #[arg(long, default_value_t = 2160)]
        height: u32,
        #[arg(long, default_value_t = 1)]
        grid_axis: u32,
    },
}

#[derive(Debug, Deserialize)]
struct CorpusFile {
    defaults: Defaults,
    cases: Vec<TortureCase>,
}

#[derive(Debug, Deserialize)]
struct Defaults {
    ssaa_axis: u32,
    cubic_tolerance_em: f32,
    h_bands: u32,
    v_bands: u32,
    min_psnr_db: f64,
    max_sparkles: u32,
}

#[derive(Debug, Deserialize)]
struct TortureCase {
    id: String,
    category: String,
    font: String,
    text: String,
    ppem: f32,
    #[serde(default)]
    subpixel_offset: [f32; 2],
    #[serde(default)]
    clreq: bool,
    numerator: Option<String>,
    denominator: Option<String>,
    min_psnr_db: Option<f64>,
    max_sparkles: Option<u32>,
}

#[derive(Debug, Serialize)]
struct CaseReport {
    id: String,
    category: String,
    font: String,
    outline_format: String,
    ppem: f32,
    glyph_count: usize,
    cubic_segments: usize,
    quad_segments: usize,
    metrics: DiffMetrics,
    min_psnr_db: f64,
    max_sparkles: u32,
    passed: bool,
    diff_png: String,
}

#[derive(Debug, Serialize)]
struct EvalReport {
    adapter_name: String,
    backend: String,
    dilation_px: f32,
    gpu_grid_axis: u32,
    ssaa_axis: u32,
    total_cases: usize,
    passed_cases: usize,
    failed_cases: usize,
    total_sparkles: u32,
    cases: Vec<CaseReport>,
    perf_4k_10k: Option<BenchmarkTiming>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Command::Eval {
            corpus,
            fonts_dir,
            out,
            dilation_px,
            grid_axis,
            filter,
            with_perf,
            strict,
        } => run_eval(
            &corpus,
            &fonts_dir,
            &out,
            dilation_px,
            grid_axis,
            filter.as_deref(),
            with_perf,
            strict,
        ),
        Command::Perf {
            fonts_dir,
            glyphs,
            width,
            height,
            grid_axis,
        } => {
            let renderer = SlugRenderer::new_headless()?;
            let timing = run_10k_perf(&renderer, &fonts_dir, glyphs, width, height, grid_axis)?;
            println!("{}", serde_json::to_string_pretty(&timing)?);
            Ok(())
        }
    }
}

fn run_eval(
    corpus_path: &Path,
    fonts_dir: &Path,
    out_dir: &Path,
    dilation_px: f32,
    grid_axis: u32,
    filter: Option<&str>,
    with_perf: bool,
    strict: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let corpus_raw = std::fs::read_to_string(corpus_path)?;
    let corpus: CorpusFile = toml::from_str(&corpus_raw)?;

    let renderer = SlugRenderer::new_headless()?;
    std::fs::create_dir_all(out_dir)?;

    let mut font_cache: HashMap<String, FontAsset> = HashMap::new();
    let mut reports = Vec::new();
    let grid_axis = grid_axis.max(1);

    println!(
        "folio-bench | adapter={} ({}) | gpu={}x ({}x{}) | cpu_ref={}x | dilation={}px",
        renderer.adapter_name(),
        renderer.backend_name(),
        grid_axis * grid_axis,
        grid_axis,
        grid_axis,
        corpus.defaults.ssaa_axis * corpus.defaults.ssaa_axis,
        dilation_px
    );
    println!(
        "{:<30} {:<16} {:>6} {:>7} {:>7} {:>8} {:>7} {:>6}",
        "CASE", "CATEGORY", "PPEM", "PSNR", "MAXERR", "DROPOUT", "CORNER", "STATE"
    );
    println!("{}", "-".repeat(96));

    for tc in &corpus.cases {
        if let Some(f) = filter {
            if !tc.id.contains(f) && !tc.category.contains(f) {
                continue;
            }
        }

        if !font_cache.contains_key(&tc.font) {
            let font_path = fonts_dir.join(&tc.font);
            let asset = FontAsset::from_file(&tc.font, &font_path)?;
            font_cache.insert(tc.font.clone(), asset);
        }
        let font = &font_cache[&tc.font];
        let fmt_label = format!("{:?}", font.outline_format()?);

        // Compute glyph placements in em-space
        struct Item {
            outline: GlyphOutline,
            x_em: f32,
            y_em: f32,
            scale: f32,
        }
        let mut items: Vec<Item> = Vec::new();
        let mut em_rules: Vec<[f32; 4]> = Vec::new(); // [x0, y0, x1, y1] in em-space

        if let (Some(num), Some(den)) = (&tc.numerator, &tc.denominator) {
            let math_metrics = font
                .math_metrics()?
                .ok_or_else(|| format!("font {} missing OpenType MATH table", tc.font))?;
            let frac = layout_math_fraction(&tc.text, num, den, font, math_metrics)?;
            for pg in frac.glyphs {
                items.push(Item {
                    outline: font.extract_glyph(pg.ch)?,
                    x_em: pg.x_em,
                    y_em: pg.y_em,
                    scale: pg.scale,
                });
            }
            let half_t = frac.rule_thickness_em * 0.5;
            em_rules.push([
                frac.rule_min_x_em,
                frac.rule_y_em - half_t,
                frac.rule_max_x_em,
                frac.rule_y_em + half_t,
            ]);
        } else if tc.clreq {
            let line = layout_clreq_line(&tc.text, font, ClreqOptions::default())?;
            for pg in line.glyphs {
                items.push(Item {
                    outline: font.extract_glyph(pg.ch)?,
                    x_em: pg.x_em,
                    y_em: pg.y_em,
                    scale: pg.scale,
                });
            }
        } else {
            let mut cursor_x = 0.0f32;
            for ch in tc.text.chars() {
                let outline = font.extract_glyph(ch)?;
                let adv = outline.advance_em;
                items.push(Item {
                    outline,
                    x_em: cursor_x,
                    y_em: 0.0,
                    scale: 1.0,
                });
                cursor_x += adv;
            }
        }

        // Determine tight canvas bounding box in em-space
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for it in &items {
            if !it.outline.commands.is_empty() {
                min_x = min_x.min(it.x_em + it.outline.bbox_min[0] * it.scale);
                min_y = min_y.min(it.y_em + it.outline.bbox_min[1] * it.scale);
                max_x = max_x.max(it.x_em + it.outline.bbox_max[0] * it.scale);
                max_y = max_y.max(it.y_em + it.outline.bbox_max[1] * it.scale);
            }
        }
        for r in &em_rules {
            min_x = min_x.min(r[0]);
            min_y = min_y.min(r[1]);
            max_x = max_x.max(r[2]);
            max_y = max_y.max(r[3]);
        }
        if !min_x.is_finite() {
            min_x = 0.0;
            min_y = 0.0;
            max_x = 1.0;
            max_y = 1.0;
        }

        let pad_px = 6.0f32;
        let width = (((max_x - min_x) * tc.ppem + pad_px * 2.0).ceil() as u32).max(16);
        let height = (((max_y - min_y) * tc.ppem + pad_px * 2.0).ceil() as u32).max(16);

        // Origin of em-space (0, 0) in pixel-space (Y-down), including subpixel test offset
        let base_x = pad_px - min_x * tc.ppem + tc.subpixel_offset[0];
        let base_y = pad_px + max_y * tc.ppem + tc.subpixel_offset[1];

        let mut packed = PackedFontBuffer::default();
        let mut gpu_instances = Vec::with_capacity(items.len() + em_rules.len());
        let mut cpu_outlines = Vec::with_capacity(items.len());
        let mut total_cubics = 0usize;
        let mut total_quads = 0usize;

        for it in &items {
            total_cubics += it.outline.cubic_count;
            let bands = it.outline.build_slug_bands(
                corpus.defaults.cubic_tolerance_em,
                corpus.defaults.h_bands,
                corpus.defaults.v_bands,
            );
            total_quads += bands.curves.len();
            let gidx = packed.push_glyph(&bands);
            let origin_px = [base_x + it.x_em * tc.ppem, base_y - it.y_em * tc.ppem];
            let eff_ppem = tc.ppem * it.scale;

            gpu_instances.push(GlyphInstance {
                origin_px,
                ppem: eff_ppem,
                glyph_index: gidx,
            });
            cpu_outlines.push(PlacedOutline {
                outline: &it.outline,
                origin_px,
                ppem: eff_ppem,
            });
        }

        let mut cpu_rules = Vec::with_capacity(em_rules.len());
        for r in &em_rules {
            let rect_g = rect_band_glyph(r[0], r[1], r[2], r[3]);
            let gidx = packed.push_glyph(&rect_g);
            gpu_instances.push(GlyphInstance {
                origin_px: [base_x, base_y],
                ppem: tc.ppem,
                glyph_index: gidx,
            });
            cpu_rules.push(PixelRule {
                x0: base_x + r[0] * tc.ppem,
                y0: base_y - r[3] * tc.ppem,
                x1: base_x + r[2] * tc.ppem,
                y1: base_y - r[1] * tc.ppem,
            });
        }

        // Avoid extreme SSAA memory on 256px hero zoom while keeping 64x on small/medium scales
        let ssaa_axis = if width * height > 256 * 256 {
            4
        } else {
            corpus.defaults.ssaa_axis
        };

        let golden = rasterize_glyphs_ssaa(
            RasterConfig {
                width,
                height,
                ssaa_axis,
            },
            &cpu_outlines,
            &cpu_rules,
        )?;
        let gpu = renderer.render_gray(
            width,
            height,
            &packed,
            &gpu_instances,
            dilation_px,
            grid_axis,
        )?;
        let metrics = compare_gray(width, height, &golden, &gpu);

        let min_psnr = tc.min_psnr_db.unwrap_or(corpus.defaults.min_psnr_db);
        let max_sp = tc.max_sparkles.unwrap_or(corpus.defaults.max_sparkles);
        let passed = metrics.psnr_db >= min_psnr && metrics.sparkle_count <= max_sp;

        // Magnify small-ppem outputs so visual diffs are immediately legible
        let zoom = if tc.ppem <= 16.0 {
            8
        } else if tc.ppem <= 40.0 {
            4
        } else if tc.ppem <= 96.0 {
            2
        } else {
            1
        };
        let diff_file = out_dir.join(format!("{}.png", tc.id));
        write_triptych_png(&diff_file, width, height, &golden, &gpu, zoom)?;

        println!(
            "{:<30} {:<16} {:>6.2} {:>6.2}dB {:>6} {:>8} {:>7} {:>6}",
            tc.id,
            tc.category,
            tc.ppem,
            metrics.psnr_db,
            metrics.max_abs_diff,
            metrics.sparkle_count,
            metrics.corner_alias_pixels,
            if passed { "PASS" } else { "FAIL" }
        );

        reports.push(CaseReport {
            id: tc.id.clone(),
            category: tc.category.clone(),
            font: tc.font.clone(),
            outline_format: fmt_label,
            ppem: tc.ppem,
            glyph_count: items.len(),
            cubic_segments: total_cubics,
            quad_segments: total_quads,
            metrics,
            min_psnr_db: min_psnr,
            max_sparkles: max_sp,
            passed,
            diff_png: diff_file.display().to_string(),
        });
    }

    let perf_4k_10k = if with_perf && filter.is_none() {
        let timing = run_10k_perf(&renderer, fonts_dir, 10_000, 3840, 2160, grid_axis)?;
        println!("{}", "-".repeat(96));
        println!(
            "PERF 4K 10,000 mixed CJK/Math glyphs ({}x): median={:.3}ms mean={:.3}ms min={:.3}ms max={:.3}ms (target < 2.000ms)",
            grid_axis * grid_axis,
            timing.median_ms,
            timing.mean_ms,
            timing.min_ms,
            timing.max_ms
        );
        Some(timing)
    } else {
        None
    };

    let passed_cases = reports.iter().filter(|r| r.passed).count();
    let failed_cases = reports.len() - passed_cases;
    let total_sparkles: u32 = reports.iter().map(|r| r.metrics.sparkle_count).sum();

    let summary = EvalReport {
        adapter_name: renderer.adapter_name().to_string(),
        backend: renderer.backend_name().to_string(),
        dilation_px,
        gpu_grid_axis: grid_axis,
        ssaa_axis: corpus.defaults.ssaa_axis,
        total_cases: reports.len(),
        passed_cases,
        failed_cases,
        total_sparkles,
        cases: reports,
        perf_4k_10k,
    };

    let report_path = out_dir.join("report.json");
    std::fs::write(&report_path, serde_json::to_string_pretty(&summary)?)?;
    println!(
        "\nSummary: {}/{} passed, {} failed, total_sparkles={} | report={}",
        passed_cases,
        summary.total_cases,
        failed_cases,
        total_sparkles,
        report_path.display()
    );

    if strict && failed_cases > 0 {
        std::process::exit(1);
    }
    Ok(())
}

fn run_10k_perf(
    renderer: &SlugRenderer,
    fonts_dir: &Path,
    glyph_count: usize,
    width: u32,
    height: u32,
    grid_axis: u32,
) -> Result<BenchmarkTiming, Box<dyn std::error::Error>> {
    let cjk = FontAsset::from_file(
        "NotoSerifCJKsc-Regular.otf",
        fonts_dir.join("NotoSerifCJKsc-Regular.otf"),
    )?;
    let math = FontAsset::from_file(
        "STIXTwoMath-Regular.otf",
        fonts_dir.join("STIXTwoMath-Regular.otf"),
    )?;

    let mut packed = PackedFontBuffer::default();
    let mut glyph_ids = Vec::new();
    for ch in "知识图谱光学排版标点挤压龘鬱齉永".chars() {
        let g = cjk.extract_glyph(ch)?.build_slug_bands(4e-4, 16, 16);
        glyph_ids.push(packed.push_glyph(&g));
    }
    for ch in "∫∑√∞∂∇αβ".chars() {
        let g = math.extract_glyph(ch)?.build_slug_bands(4e-4, 16, 16);
        glyph_ids.push(packed.push_glyph(&g));
    }

    // Arrange 10,000 visible glyphs across a 4K viewport (160 cols × 63 rows at 22px)
    let cols = 160usize;
    let ppem = 22.0f32;
    let step_x = (width as f32 - 40.0) / (cols as f32);
    let step_y = 32.0f32;
    let mut instances = Vec::with_capacity(glyph_count);
    for i in 0..glyph_count {
        let col = i % cols;
        let row = i / cols;
        let origin_px = [20.0 + col as f32 * step_x, 40.0 + row as f32 * step_y];
        instances.push(GlyphInstance {
            origin_px,
            ppem,
            glyph_index: glyph_ids[i % glyph_ids.len()],
        });
    }

    Ok(renderer.benchmark_frames(width, height, &packed, &instances, 0.0, grid_axis, 5, 25)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_accepts_explicit_with_perf_false_flag() {
        let cli = Cli::try_parse_from([
            "folio-bench",
            "eval",
            "--out",
            "artifacts",
            "--with-perf=false",
        ])
        .expect("parse --with-perf=false");
        match cli.command {
            Command::Eval { with_perf, .. } => assert!(!with_perf),
            _ => panic!("expected Eval subcommand"),
        }
    }
}
