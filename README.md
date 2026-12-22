# `folio-gpu`

Atlas-free **Rust + WebGPU (`wgpu` / WGSL)** direct-from-outline vector text engine & deterministic verification harness for dense **CJK + OpenType `MATH` + W3C CLREQ** optical typography.

Built at **Nowledge Labs** to address high-density bilingual technical corpora, inline math formulas, and zoomable knowledge-graph text rendering without texture-atlas VRAM thrashing or multi-stroke MSDF blurring — building on Eric Lengyel's public-domain **Slug** algorithm (`US10373352B1`, dedicated to the public domain March 2026).

## Workspace Layout

- `crates/curve-prep` — `skrifa`-based TrueType (`glyf`) and OpenType CFF (`CFF `) outline extraction, error-bounded cubic-to-quadratic Bézier subdivision, horizontal/vertical Slug band partitioning, OpenType `MATH` table parsing, and W3C CLREQ punctuation compression / optical hanging margin layout.
- `crates/golden-diff` — Independent 64x CPU supersampled reference rasterizer (`tiny-skia` over original cubic/quadratic outlines), deterministic `PSNR` / `max_abs_diff` / isolated `sparkle_count` (winding dropouts) / `corner_alias_pixels` metrics, and 3-panel magnified visual-diff PNG export (`CPU Golden | GPU Slug | 8x Signed Error Heatmap`).
- `crates/slug-wgpu` — Headless `wgpu` offscreen renderer + WGSL band-indexed quadratic Bézier winding-number shader (`calc_root_code`, `solve_horiz_poly`, `solve_vert_poly`, `calc_coverage`) and 4K 10k-glyph frame-time benchmark.
- `crates/folio-bench` — CLI runner executing `corpus/torture.toml` and emitting `artifacts/report.json` plus per-case triptych visual diffs.
- `corpus/torture.toml` — 20 deterministic torture cases covering Latin `glyf` baselines, dense CFF CJK ideographs (`龘/鬱/齉/曦/贏`) at 8–14px, subpixel non-integer zoom traps (`13.37px`, `27.13px`, `256px`), W3C CLREQ nested brackets, and OpenType `MATH` glyphs & fraction boxes.

## Quick Start

```bash
# 1. Fetch OFL open-source CJK, Latin, and OpenType MATH fonts
bash scripts/fetch-fonts.sh

# 2. Run unit tests + headless GPU analytic square verification
cargo test --workspace

# 3. Run the full 20-case torture corpus + 4K 10k-glyph GPU benchmark
cargo run --release -p folio-bench -- eval --out artifacts
```

Outputs are written to `artifacts/report.json` and `artifacts/<case_id>.png` (side-by-side `CPU Golden | GPU Slug | 8x Amplified Signed Error`, ready for human inspection or multimodal agent debugging loops).

## Verified Single-Sample Baseline (Apple M3 Max, Metal, `wgpu 31.0.1`)

The initial single-sample Slug baseline has **zero winding-number dropouts (`0` across all 20 cases)** and clean OpenType `MATH` / CLREQ geometry, while exposing the core coupled optimization problem that motivates this benchmark:

| Representative Case | Category | PPEM | PSNR vs 64x CPU | Max Err (/255) | Dropouts | Target |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `sparkle_extreme_zoom_256px` (`永`) | `subpixel_sparkle` | 256.0 | 41.06 dB | 52 | 0 | `>= 45.0 dB` |
| `latin_glyf_128px_zoom` (`R`) | `baseline_latin` | 128.0 | 40.81 dB | 62 | 0 | `>= 45.0 dB` |
| `math_cff_integral_sigma_36px` (`∫∑√∞∂∇`) | `math_opentype` | 36.0 | 38.41 dB | 59 | 0 | `>= 45.0 dB` |
| `math_cff_fraction_box_32px` | `math_opentype` | 32.0 | 37.73 dB | 63 | 0 | `>= 45.0 dB` |
| `clreq_nested_brackets_24px` | `clreq_bilingual` | 24.0 | 34.13 dB | 69 | 0 | `>= 45.0 dB` |
| `cjk_cff_yu_10px` (`鬱`) | `dense_cjk_cff` | 10.0 | 25.84 dB | 81 | 0 | `>= 45.0 dB` |
| `cjk_cff_dense_trio_12px` (`龘鬱齉`) | `dense_cjk_cff` | 12.0 | 23.60 dB | 84 | 0 | `>= 45.0 dB` |

- **4K 10,000 mixed CJK/Math glyphs**: `median = 3.155 ms` (`min = 2.651 ms`, `max = 5.960 ms`; target `< 2.000 ms`).

### Why This Is a Hard Cross-Layer Target

1. **Accuracy vs. Latency Trade-off**: Naive multi-sample supersampling in WGSL closes the 12px CFF CJK PSNR gap (`23.6 dB` -> `>45 dB`), but blows past the `2.0 ms` 4K frame budget by 3–5×.
2. **Numerical Precision vs. Bandwidth**: Compressing band/curve tables (`f16`, shared curve deduplication, adaptive band counts, texture-cached fetches) cuts memory bandwidth toward `< 2.0 ms`, but aggressively shrinking precision risks introducing `f32`/`f16` root-finding dropouts (`DROPOUT > 0`) on acute CFF CJK stroke intersections and small math radicals.
