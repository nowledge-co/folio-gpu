# `folio-gpu`

Atlas-free **Rust + WebGPU (`wgpu` / WGSL)** direct-from-outline vector text engine & deterministic verification harness for dense **CJK + OpenType `MATH` + W3C CLREQ** optical typography.

Built at **Nowledge Labs** to address high-density bilingual technical corpora, inline math formulas, and zoomable knowledge-graph text rendering without texture-atlas VRAM thrashing or multi-stroke MSDF blurring — building on Eric Lengyel's public-domain **Slug** algorithm (`US10373352B1`, dedicated to the public domain March 2026).

## Workspace Layout

- `crates/curve-prep` — `skrifa`-based TrueType (`glyf`) and OpenType CFF (`CFF `) outline extraction, error-bounded cubic-to-quadratic Bézier subdivision, horizontal/vertical Slug band partitioning, OpenType `MATH` table parsing, and W3C CLREQ punctuation compression / optical hanging margin layout.
- `crates/golden-diff` — Independent 64x CPU supersampled reference rasterizer (`tiny-skia` over original cubic/quadratic outlines), deterministic `PSNR` / `max_abs_diff` / isolated `sparkle_count` (winding dropouts) / `corner_alias_pixels` metrics, and 3-panel magnified visual-diff PNG export (`CPU Golden | GPU Slug | 8x Signed Error Heatmap`).
- `crates/slug-wgpu` — Headless `wgpu` offscreen renderer + WGSL band-indexed quadratic Bézier winding-number shader (`calc_root_code`, `solve_horiz_poly`, `solve_vert_poly`, `calc_coverage`) with configurable `1x` / `4x` / `16x` sub-box supersampling (`--grid-axis 1|2|4`) and a 4K 10,000-glyph frame-time benchmark.
- `crates/folio-bench` — CLI runner executing `corpus/torture.toml` and emitting `artifacts/<run>/report.json` plus per-case triptych visual diffs.
- `corpus/torture.toml` — 20 deterministic torture cases covering Latin `glyf` baselines, dense CFF CJK ideographs (`龘/鬱/齉/曦/贏`) at 8–14px, subpixel non-integer zoom traps (`13.37px`, `27.13px`, `256px`), W3C CLREQ nested brackets, and OpenType `MATH` glyphs & fraction boxes.

## Quick Start

```bash
# 1. Fetch OFL open-source CJK, Latin, and OpenType MATH fonts
bash scripts/fetch-fonts.sh

# 2. Run unit tests + headless GPU analytic edge & 90-deg corner tests
cargo test --workspace

# 3. Reproduce the 1x / 4x / 16x accuracy-vs-latency Pareto ablation
cargo run --release -p folio-bench -- eval --grid-axis 1 --out artifacts/1x
cargo run --release -p folio-bench -- eval --grid-axis 2 --out artifacts/4x
cargo run --release -p folio-bench -- eval --grid-axis 4 --out artifacts/16x
```

Outputs are written to `artifacts/<run>/report.json` and `artifacts/<run>/<case_id>.png` (side-by-side `CPU Golden | GPU Slug | 8x Amplified Signed Error`, ready for human inspection or multimodal agent debugging loops).

## Verified Quality-vs-Latency Pareto Wall (Apple M3 Max, Metal, `wgpu 31.0.1`)

All three baselines produce **zero winding-number dropouts (`0/20` across the corpus)** and confirm exact geometric parity against 64x CPU `tiny-skia` as supersampling increases — exposing a **~20× coupled accuracy-vs-latency gap** between naive WGSL sub-box supersampling and our `< 2.0 ms` 4K/10k-glyph target:

| Mode | Corpus Pass (`>= 45 dB`, `0` dropout) | `latin_glyf_64px` (`AgQ&`) | `math_cff_fraction_box_32px` | `clreq_nested_brackets_24px` | `cjk_cff_yu_10px` (`鬱`) | `cjk_cff_dense_trio_12px` (`龘鬱齉`) | 4K 10k-Glyph Median |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x` (`--grid-axis 1`) | **0 / 20** | 38.08 dB (err 62) | 37.73 dB (err 63) | 34.13 dB (err 69) | 25.84 dB (err 81) | 23.60 dB (err 84) | **2.933 ms** |
| `4x` (`--grid-axis 2`) | **6 / 20** | 47.59 dB (err 17) | 47.36 dB (err 20) | 43.98 dB (err 24) | 38.03 dB (err 26) | 33.21 dB (err 42) | **9.073 ms** |
| `16x` (`--grid-axis 4`) | **18 / 20** | 51.56 dB (err 7) | 53.32 dB (err 8) | 49.19 dB (err 10) | 45.04 dB (err 10) | 42.31 dB (err 15) | **40.239 ms** |
| **Target** | **20 / 20** | `>= 45 dB` | `>= 45 dB` | `>= 45 dB` | `>= 45 dB` | `>= 45 dB` | **`< 2.000 ms`** |

### Why Naive Single-Layer Fixes Fail

1. **Pure shader supersampling breaks frame budgets**: Scaling from `1x` to `16x` lifts dense CFF CJK (`10px 鬱`, `12px 龘鬱齉`) by `+18.7 to +19.2 dB` and eliminates 90° corner bias (`CORNER = 0`), but inflates 4K 10,000-glyph latency from `2.93 ms` to `40.24 ms` (20× over budget).
2. **Pure bandwidth compression risks root dropouts**: Packing bands/curves aggressively (`f16` textures, shared-vertex curve deduplication, adaptive band resolution, scale-adaptive supersampling + dynamic glyph dilation) is required to break `< 2.0 ms`, yet tightening precision without tightly coupled CPU band bounds and `f32`/`f16` root guards triggers single-pixel winding dropouts (`DROPOUT > 0`) on acute CFF CJK stroke intersections and small math radicals.
