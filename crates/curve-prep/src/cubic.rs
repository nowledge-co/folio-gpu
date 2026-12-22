use serde::{Deserialize, Serialize};

/// 2D point in normalized em-space (Y-up, baseline at y = 0).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2 {
    pub x: f32,
    pub y: f32,
}

impl Point2 {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y)
    }

    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        Self::new(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
        )
    }

    #[inline]
    pub fn hypot(self) -> f32 {
        self.x.hypot(self.y)
    }
}

/// Quadratic Bézier curve segment in em-space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuadCurve {
    pub p1: Point2,
    pub p2: Point2,
    pub p3: Point2,
}

impl QuadCurve {
    #[inline]
    pub const fn new(p1: Point2, p2: Point2, p3: Point2) -> Self {
        Self { p1, p2, p3 }
    }

    #[inline]
    pub fn eval(self, t: f32) -> Point2 {
        let u = 1.0 - t;
        Point2::new(
            u * u * self.p1.x + 2.0 * u * t * self.p2.x + t * t * self.p3.x,
            u * u * self.p1.y + 2.0 * u * t * self.p2.y + t * t * self.p3.y,
        )
    }

    #[inline]
    pub fn min_x(self) -> f32 {
        self.p1.x.min(self.p2.x).min(self.p3.x)
    }

    #[inline]
    pub fn max_x(self) -> f32 {
        self.p1.x.max(self.p2.x).max(self.p3.x)
    }

    #[inline]
    pub fn min_y(self) -> f32 {
        self.p1.y.min(self.p2.y).min(self.p3.y)
    }

    #[inline]
    pub fn max_y(self) -> f32 {
        self.p1.y.max(self.p2.y).max(self.p3.y)
    }

    /// True if all three control points lie on the same horizontal line (within eps).
    #[inline]
    pub fn is_horizontal(self, eps: f32) -> bool {
        (self.p1.y - self.p2.y).abs() <= eps && (self.p2.y - self.p3.y).abs() <= eps
    }

    /// True if all three control points lie on the same vertical line (within eps).
    #[inline]
    pub fn is_vertical(self, eps: f32) -> bool {
        (self.p1.x - self.p2.x).abs() <= eps && (self.p2.x - self.p3.x).abs() <= eps
    }
}

/// Convert a straight line segment into a degenerate quadratic Bézier with midpoint control point.
#[inline]
pub fn line_to_quadratic(p0: Point2, p1: Point2) -> QuadCurve {
    QuadCurve::new(p0, p0.lerp(p1, 0.5), p1)
}

/// Exact upper bound on the deviation between a cubic Bézier `(p0, p1, p2, p3)`
/// and its midpoint quadratic approximation `Q(p0, q_ctrl, p3)` where
/// `q_ctrl = (3*(p1 + p2) - (p0 + p3)) / 4`.
///
/// The error polynomial is `E(t) = C(t) - Q(t) = (t(1-t)(2t-1)/2) * (p3 - 3*p2 + 3*p1 - p0)`.
/// The maximum of `|t(1-t)(2t-1)/2|` on `[0, 1]` occurs at `t = (3 ± sqrt(3)) / 6`
/// and equals `sqrt(3) / 36`.
#[inline]
fn cubic_midpoint_quad_error(p0: Point2, p1: Point2, p2: Point2, p3: Point2) -> f32 {
    // d = p3 - 3*p2 + 3*p1 - p0
    let dx = p3.x - 3.0 * p2.x + 3.0 * p1.x - p0.x;
    let dy = p3.y - 3.0 * p2.y + 3.0 * p1.y - p0.y;
    const SQRT3_OVER_36: f32 = 0.048_112_522;
    dx.hypot(dy) * SQRT3_OVER_36
}

/// Adaptively approximate a CFF/OpenType cubic Bézier curve `(p0, p1, p2, p3)`
/// with a chain of quadratic Bézier curves within `tolerance` em units.
///
/// Uses exact error scaling (subdividing a cubic into `n` uniform segments reduces
/// midpoint-quadratic error by `1 / n^3`), capped at `max_segments` for safety.
pub fn cubic_to_quadratics(
    p0: Point2,
    p1: Point2,
    p2: Point2,
    p3: Point2,
    tolerance: f32,
    out: &mut Vec<QuadCurve>,
) {
    let tol = tolerance.max(1e-6);
    let err = cubic_midpoint_quad_error(p0, p1, p2, p3);
    let n = if err <= tol {
        1usize
    } else {
        ((err / tol).cbrt().ceil() as usize).clamp(1, 32)
    };

    // Subdivide cubic into `n` sub-cubics over [i/n, (i+1)/n] using blossom / de Casteljau
    let mut cur_p0 = p0;
    let mut cur_p1 = p1;
    let mut cur_p2 = p2;
    let cur_p3 = p3;

    for remaining in (1..=n).rev() {
        let (seg0, seg1, seg2, seg3) = if remaining == 1 {
            (cur_p0, cur_p1, cur_p2, cur_p3)
        } else {
            let t = 1.0 / (remaining as f32);
            let q0 = cur_p0.lerp(cur_p1, t);
            let q1 = cur_p1.lerp(cur_p2, t);
            let q2 = cur_p2.lerp(cur_p3, t);
            let r0 = q0.lerp(q1, t);
            let r1 = q1.lerp(q2, t);
            let s = r0.lerp(r1, t);

            let left = (cur_p0, q0, r0, s);
            cur_p0 = s;
            cur_p1 = r1;
            cur_p2 = q2;
            // cur_p3 unchanged
            left
        };

        // Midpoint quadratic control point: Q1 = 0.75*(seg1 + seg2) - 0.25*(seg0 + seg3)
        let ctrl = Point2::new(
            0.75 * (seg1.x + seg2.x) - 0.25 * (seg0.x + seg3.x),
            0.75 * (seg1.y + seg2.y) - 0.25 * (seg0.y + seg3.y),
        );
        out.push(QuadCurve::new(seg0, ctrl, seg3));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_cubic(p0: Point2, p1: Point2, p2: Point2, p3: Point2, t: f32) -> Point2 {
        let u = 1.0 - t;
        let b0 = u * u * u;
        let b1 = 3.0 * u * u * t;
        let b2 = 3.0 * u * t * t;
        let b3 = t * t * t;
        Point2::new(
            b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
            b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
        )
    }

    #[test]
    fn line_to_quadratic_places_control_point_at_exact_midpoint() {
        let q = line_to_quadratic(Point2::new(0.1, 0.2), Point2::new(0.9, 0.6));
        assert_eq!(q.p1, Point2::new(0.1, 0.2));
        assert!((q.p2.x - 0.5).abs() < 1e-6);
        assert!((q.p2.y - 0.4).abs() < 1e-6);
        assert_eq!(q.p3, Point2::new(0.9, 0.6));
    }

    #[test]
    fn s_shaped_cubic_subdivision_respects_tolerance_and_endpoints() {
        // S-curve typical of CFF integral/CJK strokes (inflection point in the middle)
        let p0 = Point2::new(0.0, 0.0);
        let p1 = Point2::new(0.0, 1.0);
        let p2 = Point2::new(1.0, 0.0);
        let p3 = Point2::new(1.0, 1.0);
        let tol = 5e-4;

        let mut quads = Vec::new();
        cubic_to_quadratics(p0, p1, p2, p3, tol, &mut quads);

        assert!(quads.len() >= 2, "S-curve must subdivide into >= 2 quads");
        assert_eq!(quads.first().unwrap().p1, p0);
        assert_eq!(quads.last().unwrap().p3, p3);

        // Verify exact C0 continuity between consecutive quadratics
        for w in quads.windows(2) {
            assert_eq!(w[0].p3, w[1].p1);
        }

        // Verify pointwise deviation at matched parameter across the entire curve
        let n = quads.len() as f32;
        let mut max_err = 0.0f32;
        for (idx, q) in quads.iter().enumerate() {
            for step in 0..=40 {
                let local_t = step as f32 / 40.0;
                let global_t = (idx as f32 + local_t) / n;
                let c_pt = eval_cubic(p0, p1, p2, p3, global_t);
                let q_pt = q.eval(local_t);
                let dist = c_pt.sub(q_pt).hypot();
                max_err = max_err.max(dist);
            }
        }
        assert!(
            max_err <= tol * 1.05,
            "max approximation error {max_err} exceeded tolerance {tol}"
        );
    }

    #[test]
    fn collinear_cubic_does_not_over_subdivide() {
        let p0 = Point2::new(0.0, 0.0);
        let p1 = Point2::new(0.3333, 0.0);
        let p2 = Point2::new(0.6667, 0.0);
        let p3 = Point2::new(1.0, 0.0);

        let mut quads = Vec::new();
        cubic_to_quadratics(p0, p1, p2, p3, 1e-4, &mut quads);
        assert_eq!(quads.len(), 1);
    }
}
