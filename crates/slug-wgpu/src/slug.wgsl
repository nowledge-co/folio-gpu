// Slug-inspired direct-from-outline quadratic Bézier vector text shader in WGSL.
// Algorithm: Eric Lengyel's Slug method (US10373352B1, dedicated to public domain March 2026).

struct Uniforms {
    viewport: vec2<f32>,
    dilation_px: f32,
    grid_axis: u32, // 1 => 1x baseline, 2 => 4x (2x2 sub-box), 4 => 16x (4x4 sub-box)
}

struct GpuGlyphHeader {
    bbox_min: vec2<f32>,
    bbox_max: vec2<f32>,
    h_band_offset: u32,
    h_band_count: u32,
    v_band_offset: u32,
    v_band_count: u32,
}

struct GpuQuadCurve {
    p1: vec2<f32>,
    p2: vec2<f32>,
    p3: vec2<f32>,
    bounds_max: vec2<f32>,
}

struct GpuBandRange {
    offset: u32,
    count: u32,
}

struct GpuGlyphInstance {
    origin_px: vec2<f32>,
    ppem: f32,
    glyph_index: u32,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> glyphs: array<GpuGlyphHeader>;
@group(0) @binding(2) var<storage, read> curves: array<GpuQuadCurve>;
@group(0) @binding(3) var<storage, read> h_bands: array<GpuBandRange>;
@group(0) @binding(4) var<storage, read> h_indices: array<u32>;
@group(0) @binding(5) var<storage, read> v_bands: array<GpuBandRange>;
@group(0) @binding(6) var<storage, read> v_indices: array<u32>;
@group(0) @binding(7) var<storage, read> instances: array<GpuGlyphInstance>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) em_pos: vec2<f32>,
    @location(1) ppem: f32,
    @location(2) @interpolate(flat) glyph_index: u32,
}

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    let inst = instances[iid];
    let g = glyphs[inst.glyph_index];

    // Pad quad by 1.5px + dilation in em-space so AA edge fringes are never clipped.
    let pad_em = (1.5 + uniforms.dilation_px) / max(inst.ppem, 1e-3);
    let min_em = g.bbox_min - vec2<f32>(pad_em, pad_em);
    let max_em = g.bbox_max + vec2<f32>(pad_em, pad_em);

    var em_pos: vec2<f32>;
    switch vid {
        case 0u: { em_pos = vec2<f32>(min_em.x, min_em.y); }
        case 1u: { em_pos = vec2<f32>(max_em.x, min_em.y); }
        case 2u: { em_pos = vec2<f32>(max_em.x, max_em.y); }
        case 3u: { em_pos = vec2<f32>(min_em.x, min_em.y); }
        case 4u: { em_pos = vec2<f32>(max_em.x, max_em.y); }
        default: { em_pos = vec2<f32>(min_em.x, max_em.y); }
    }

    // Map em-space (Y-up) -> pixel-space (Y-down) -> clip-space NDC (Y-up).
    let px = inst.origin_px.x + em_pos.x * inst.ppem;
    let py = inst.origin_px.y - em_pos.y * inst.ppem;
    let ndc_x = (px / uniforms.viewport.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (py / uniforms.viewport.y) * 2.0;

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.em_pos = em_pos;
    out.ppem = inst.ppem;
    out.glyph_index = inst.glyph_index;
    return out;
}

// Root eligibility equivalence class lookup (Lengyel, SlugPixelShader.hlsl).
// Bit 0 => root t1 eligible (crossing + to -), Bit 8 => root t2 eligible (crossing - to +).
fn calc_root_code(y1: f32, y2: f32, y3: f32) -> u32 {
    let i1 = bitcast<u32>(y1) >> 31u;
    let i2 = bitcast<u32>(y2) >> 30u;
    let i3 = bitcast<u32>(y3) >> 29u;
    var shift = (i2 & 2u) | (i1 & ~2u);
    shift = (i3 & 4u) | (shift & ~4u);
    return (0x2E74u >> shift) & 0x0101u;
}

fn solve_horiz_poly(p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>) -> vec2<f32> {
    let a = p1 - 2.0 * p2 + p3;
    let b = p1 - p2;
    let ra = 1.0 / a.y;
    let rb = 0.5 / b.y;
    let d = sqrt(max(b.y * b.y - a.y * p1.y, 0.0));
    var t1 = (b.y - d) * ra;
    var t2 = (b.y + d) * ra;
    if abs(a.y) < (1.0 / 65536.0) {
        t1 = p1.y * rb;
        t2 = t1;
    }
    let x1 = (a.x * t1 - 2.0 * b.x) * t1 + p1.x;
    let x2 = (a.x * t2 - 2.0 * b.x) * t2 + p1.x;
    return vec2<f32>(x1, x2);
}

fn solve_vert_poly(p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>) -> vec2<f32> {
    let a = p1 - 2.0 * p2 + p3;
    let b = p1 - p2;
    let ra = 1.0 / a.x;
    let rb = 0.5 / b.x;
    let d = sqrt(max(b.x * b.x - a.x * p1.x, 0.0));
    var t1 = (b.x - d) * ra;
    var t2 = (b.x + d) * ra;
    if abs(a.x) < (1.0 / 65536.0) {
        t1 = p1.x * rb;
        t2 = t1;
    }
    let y1 = (a.y * t1 - 2.0 * b.y) * t1 + p1.y;
    let y2 = (a.y * t2 - 2.0 * b.y) * t2 + p1.y;
    return vec2<f32>(y1, y2);
}

fn calc_coverage(xcov: f32, ycov: f32, xwgt: f32, ywgt: f32) -> f32 {
    let weighted = abs(xcov * xwgt + ycov * ywgt) / max(xwgt + ywgt, 1.0 / 65536.0);
    let coverage = max(weighted, min(abs(xcov), abs(ycov)));
    return clamp(coverage, 0.0, 1.0);
}

fn eval_slug_sample(em_pos: vec2<f32>, sub_ppem: f32, g: GpuGlyphHeader, margin_em: f32) -> f32 {
    let bbox_size = max(g.bbox_max - g.bbox_min, vec2<f32>(1e-6, 1e-6));
    let norm = (em_pos - g.bbox_min) / bbox_size;

    // Horizontal ray evaluation (+x direction)
    var xcov: f32 = 0.0;
    var xwgt: f32 = 0.0;
    if g.h_band_count > 0u {
        let h_idx = u32(clamp(floor(norm.y * f32(g.h_band_count)), 0.0, f32(g.h_band_count - 1u)));
        let band = h_bands[g.h_band_offset + h_idx];
        for (var i: u32 = 0u; i < band.count; i = i + 1u) {
            let curve = curves[h_indices[band.offset + i]];
            if curve.bounds_max.x < (em_pos.x - margin_em) {
                break;
            }
            let p1 = curve.p1 - em_pos;
            let p2 = curve.p2 - em_pos;
            let p3 = curve.p3 - em_pos;
            let code = calc_root_code(p1.y, p2.y, p3.y);
            if code != 0u {
                let r = solve_horiz_poly(p1, p2, p3) * sub_ppem;
                if (code & 1u) != 0u {
                    xcov = xcov + clamp(r.x + 0.5, 0.0, 1.0);
                    xwgt = max(xwgt, clamp(1.0 - abs(r.x) * 2.0, 0.0, 1.0));
                }
                if code > 1u {
                    xcov = xcov - clamp(r.y + 0.5, 0.0, 1.0);
                    xwgt = max(xwgt, clamp(1.0 - abs(r.y) * 2.0, 0.0, 1.0));
                }
            }
        }
    }

    // Vertical ray evaluation (+y direction)
    var ycov: f32 = 0.0;
    var ywgt: f32 = 0.0;
    if g.v_band_count > 0u {
        let v_idx = u32(clamp(floor(norm.x * f32(g.v_band_count)), 0.0, f32(g.v_band_count - 1u)));
        let band = v_bands[g.v_band_offset + v_idx];
        for (var i: u32 = 0u; i < band.count; i = i + 1u) {
            let curve = curves[v_indices[band.offset + i]];
            if curve.bounds_max.y < (em_pos.y - margin_em) {
                break;
            }
            let p1 = curve.p1 - em_pos;
            let p2 = curve.p2 - em_pos;
            let p3 = curve.p3 - em_pos;
            let code = calc_root_code(p1.x, p2.x, p3.x);
            if code != 0u {
                let r = solve_vert_poly(p1, p2, p3) * sub_ppem;
                if (code & 1u) != 0u {
                    ycov = ycov - clamp(r.x + 0.5, 0.0, 1.0);
                    ywgt = max(ywgt, clamp(1.0 - abs(r.x) * 2.0, 0.0, 1.0));
                }
                if code > 1u {
                    ycov = ycov + clamp(r.y + 0.5, 0.0, 1.0);
                    ywgt = max(ywgt, clamp(1.0 - abs(r.y) * 2.0, 0.0, 1.0));
                }
            }
        }
    }

    return calc_coverage(xcov, ycov, xwgt, ywgt);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let g = glyphs[in.glyph_index];
    let ppem = max(in.ppem, 1e-3);
    let axis = max(uniforms.grid_axis, 1u);
    let axis_f = f32(axis);
    let sub_ppem = ppem * axis_f;
    let margin_em = (1.0 + uniforms.dilation_px) / sub_ppem;

    if axis == 1u {
        let cov = eval_slug_sample(in.em_pos, ppem, g, margin_em);
        return vec4<f32>(cov, cov, cov, cov);
    }

    // Uniform axis × axis sub-box partition of the pixel square [px, px+1] × [py, py+1].
    let step_em = 1.0 / sub_ppem;
    let start = -0.5 * (axis_f - 1.0);
    var sum: f32 = 0.0;
    for (var sy: u32 = 0u; sy < axis; sy = sy + 1u) {
        let dy = (start + f32(sy)) * step_em;
        for (var sx: u32 = 0u; sx < axis; sx = sx + 1u) {
            let dx = (start + f32(sx)) * step_em;
            sum = sum + eval_slug_sample(in.em_pos + vec2<f32>(dx, dy), sub_ppem, g, margin_em);
        }
    }
    let cov = sum / (axis_f * axis_f);
    return vec4<f32>(cov, cov, cov, cov);
}
