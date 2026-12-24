use crate::MediaError;
use serde::{Deserialize, Serialize};
use skydive_protocol::{
    scale_to_patch_budget, TileDimensions, CRUISING_PATCH_BUDGET, HARD_MAX_PATCH_BUDGET,
    INSPECT_PATCH_BUDGET, MIN_FRAME_DIM_PX,
};

/// Minimum reference downscale uplift factor used during cruising budget planning.
pub const MIN_REFERENCE_SCALE: f64 = 0.41;

/// Target scale factor used when planning an inspect frame relative to source dimensions.
pub const INSPECT_PLAN_SCALE: f64 = 0.78;

/// Planned dual-tier dimensions for a source frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScalingPlan {
    pub source_width: u32,
    pub source_height: u32,
    pub cruising: TileDimensions,
    /// `None` when the `0.78x` inspect plan is not strictly larger than `cruising`.
    pub inspect: Option<TileDimensions>,
    pub cruising_scale: f64,
    pub inspect_scale: Option<f64>,
}

/// Dual-tier 32x32 patch budget scaler supporting Skydive's cruising (`<= 768`),
/// inspect (`<= 2048`), and hard cap (`<= 4096`) budgets.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TileBudgetScaler {
    pub cruising_budget: u32,
    pub inspect_budget: u32,
    pub hard_max_budget: u32,
    pub min_reference_scale: f64,
    pub inspect_scale: f64,
}

impl Default for TileBudgetScaler {
    fn default() -> Self {
        Self {
            cruising_budget: CRUISING_PATCH_BUDGET,
            inspect_budget: INSPECT_PATCH_BUDGET,
            hard_max_budget: HARD_MAX_PATCH_BUDGET,
            min_reference_scale: MIN_REFERENCE_SCALE,
            inspect_scale: INSPECT_PLAN_SCALE,
        }
    }
}

impl TileBudgetScaler {
    pub fn new(cruising_budget: u32, inspect_budget: u32) -> Self {
        let hard_max = HARD_MAX_PATCH_BUDGET;
        Self {
            cruising_budget: cruising_budget.clamp(4, hard_max),
            inspect_budget: inspect_budget.clamp(4, hard_max),
            hard_max_budget: hard_max,
            min_reference_scale: MIN_REFERENCE_SCALE,
            inspect_scale: INSPECT_PLAN_SCALE,
        }
    }

    pub fn with_hard_max_budget(mut self, hard_max: u32) -> Self {
        let cap = hard_max.clamp(4, HARD_MAX_PATCH_BUDGET);
        self.hard_max_budget = cap;
        self.cruising_budget = self.cruising_budget.min(cap);
        self.inspect_budget = self.inspect_budget.min(cap);
        self
    }

    pub fn with_min_reference_scale(mut self, scale: f64) -> Self {
        self.min_reference_scale = scale.clamp(0.05, 1.0);
        self
    }

    pub fn with_inspect_scale(mut self, scale: f64) -> Self {
        self.inspect_scale = scale.clamp(0.05, 1.0);
        self
    }

    /// Computes cruising dimensions fitting `cruising_budget` (capped by `hard_max_budget`).
    ///
    /// If budget permits, ensures dimensions are at least the `0.41x` minimum reference
    /// uplift of the source frame without exceeding `cruising_budget`.
    pub fn plan_cruising(&self, src_w: u32, src_h: u32) -> TileDimensions {
        let budget = self.cruising_budget.min(self.hard_max_budget).max(4);
        let base = scale_to_patch_budget(src_w, src_h, budget);
        let uplift = scaled_even_dims(src_w, src_h, self.min_reference_scale);
        let uplift_fitted = scale_to_patch_budget(uplift.0, uplift.1, budget);
        if uplift_fitted.width > base.width && uplift_fitted.height > base.height {
            uplift_fitted
        } else {
            base
        }
    }

    /// Computes cruising dimensions from a requested scale factor, applying Skydive's
    /// `0.41x` minimum reference uplift and then capping at `cruising_budget` (`<= 768`).
    pub fn plan_cruising_with_scale(
        &self,
        src_w: u32,
        src_h: u32,
        requested_scale: f64,
    ) -> TileDimensions {
        let budget = self.cruising_budget.min(self.hard_max_budget).max(4);
        let clamped = requested_scale
            .max(self.min_reference_scale)
            .clamp(0.05, 1.0);
        let (target_w, target_h) = scaled_even_dims(src_w, src_h, clamped);
        scale_to_patch_budget(target_w, target_h, budget)
    }

    /// Plans inspect dimensions at `0.78x` of the source size, capped at `inspect_budget`
    /// (`<= 2048`). Returns `None` if the resulting dimensions are not strictly larger
    /// than `cruising`.
    pub fn plan_inspect(
        &self,
        src_w: u32,
        src_h: u32,
        cruising: TileDimensions,
    ) -> Option<TileDimensions> {
        let budget = self.inspect_budget.min(self.hard_max_budget).max(4);
        let (target_w, target_h) = scaled_even_dims(src_w, src_h, self.inspect_scale);
        let candidate = scale_to_patch_budget(target_w, target_h, budget);

        let strictly_larger = candidate.width >= cruising.width
            && candidate.height >= cruising.height
            && (candidate.width > cruising.width || candidate.height > cruising.height);

        if strictly_larger {
            Some(candidate)
        } else {
            None
        }
    }

    /// Produces a complete cruising + optional inspect scaling plan for `(src_w, src_h)`.
    pub fn plan(&self, src_w: u32, src_h: u32) -> ScalingPlan {
        let cruising = self.plan_cruising(src_w, src_h);
        let inspect = self.plan_inspect(src_w, src_h, cruising);
        let cruising_scale = effective_scale(src_w, src_h, cruising);
        let inspect_scale = inspect.map(|d| effective_scale(src_w, src_h, d));
        ScalingPlan {
            source_width: src_w,
            source_height: src_h,
            cruising,
            inspect,
            cruising_scale,
            inspect_scale,
        }
    }

    /// Produces a scaling plan using an explicit requested cruising scale (with `0.41x` uplift).
    pub fn plan_with_scale(
        &self,
        src_w: u32,
        src_h: u32,
        requested_cruising_scale: f64,
    ) -> ScalingPlan {
        let cruising = self.plan_cruising_with_scale(src_w, src_h, requested_cruising_scale);
        let inspect = self.plan_inspect(src_w, src_h, cruising);
        let cruising_scale = effective_scale(src_w, src_h, cruising);
        let inspect_scale = inspect.map(|d| effective_scale(src_w, src_h, d));
        ScalingPlan {
            source_width: src_w,
            source_height: src_h,
            cruising,
            inspect,
            cruising_scale,
            inspect_scale,
        }
    }
}

fn scaled_even_dims(src_w: u32, src_h: u32, scale: f64) -> (u32, u32) {
    let sw = src_w.max(MIN_FRAME_DIM_PX);
    let sh = src_h.max(MIN_FRAME_DIM_PX);
    let mut w = ((sw as f64 * scale).floor() as u32)
        .clamp(MIN_FRAME_DIM_PX, sw)
        & !1;
    let mut h = ((sh as f64 * scale).floor() as u32)
        .clamp(MIN_FRAME_DIM_PX, sh)
        & !1;
    if w < MIN_FRAME_DIM_PX {
        w = MIN_FRAME_DIM_PX;
    }
    if h < MIN_FRAME_DIM_PX {
        h = MIN_FRAME_DIM_PX;
    }
    (w, h)
}

fn effective_scale(src_w: u32, src_h: u32, dst: TileDimensions) -> f64 {
    let sx = dst.width as f64 / src_w.max(1) as f64;
    let sy = dst.height as f64 / src_h.max(1) as f64;
    (sx + sy) * 0.5
}

/// Bilinearly scales a tightly packed 4-byte-per-pixel BGRA (or RGBA) image.
pub fn scale_bgra_frame(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, MediaError> {
    if src_w == 0 || src_h == 0 {
        return Err(MediaError::InvalidDimensions {
            width: src_w,
            height: src_h,
            reason: "source dimensions must be > 0".into(),
        });
    }
    if dst_w == 0 || dst_h == 0 {
        return Err(MediaError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
            reason: "destination dimensions must be > 0".into(),
        });
    }
    let src_stride = (src_w as usize)
        .checked_mul(4)
        .ok_or_else(|| MediaError::InvalidDimensions {
            width: src_w,
            height: src_h,
            reason: "source stride overflow".into(),
        })?;
    scale_bgra_with_stride(src, src_w, src_h, src_stride, dst_w, dst_h)
}

/// Bilinearly scales a 4-byte-per-pixel BGRA (or RGBA) image with an arbitrary row stride.
pub fn scale_bgra_with_stride(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_stride: usize,
    dst_w: u32,
    dst_h: u32,
) -> Result<Vec<u8>, MediaError> {
    if src_w == 0 || src_h == 0 {
        return Err(MediaError::InvalidDimensions {
            width: src_w,
            height: src_h,
            reason: "source dimensions must be > 0".into(),
        });
    }
    if dst_w == 0 || dst_h == 0 {
        return Err(MediaError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
            reason: "destination dimensions must be > 0".into(),
        });
    }
    let min_stride = (src_w as usize)
        .checked_mul(4)
        .ok_or_else(|| MediaError::InvalidDimensions {
            width: src_w,
            height: src_h,
            reason: "source stride overflow".into(),
        })?;
    if src_stride < min_stride {
        return Err(MediaError::InvalidBufferSize {
            expected: min_stride,
            actual: src_stride,
        });
    }
    let required = src_stride
        .checked_mul((src_h as usize).saturating_sub(1))
        .and_then(|r| r.checked_add(min_stride))
        .ok_or_else(|| MediaError::InvalidDimensions {
            width: src_w,
            height: src_h,
            reason: "source buffer size overflow".into(),
        })?;
    if src.len() < required {
        return Err(MediaError::InvalidBufferSize {
            expected: required,
            actual: src.len(),
        });
    }

    let out_len = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| MediaError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
            reason: "destination buffer size overflow".into(),
        })?;

    if src_w == dst_w && src_h == dst_h {
        let mut out = vec![0u8; out_len];
        for y in 0..src_h as usize {
            let s_off = y * src_stride;
            let d_off = y * min_stride;
            out[d_off..d_off + min_stride].copy_from_slice(&src[s_off..s_off + min_stride]);
        }
        return Ok(out);
    }

    let mut out = vec![0u8; out_len];
    let max_sx = (src_w - 1) as f64;
    let max_sy = (src_h - 1) as f64;
    let scale_x = src_w as f64 / dst_w as f64;
    let scale_y = src_h as f64 / dst_h as f64;

    for dy in 0..dst_h {
        let sy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h as usize - 1);
        let wy = sy - y0 as f64;
        let wy0 = 1.0 - wy;

        let row0 = y0 * src_stride;
        let row1 = y1 * src_stride;
        let dst_row = dy as usize * dst_w as usize * 4;

        for dx in 0..dst_w {
            let sx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w as usize - 1);
            let wx = sx - x0 as f64;
            let wx0 = 1.0 - wx;

            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            let p00 = row0 + x0 * 4;
            let p10 = row0 + x1 * 4;
            let p01 = row1 + x0 * 4;
            let p11 = row1 + x1 * 4;
            let dp = dst_row + dx as usize * 4;

            for c in 0..4 {
                let val = src[p00 + c] as f64 * w00
                    + src[p10 + c] as f64 * w10
                    + src[p01 + c] as f64 * w01
                    + src[p11 + c] as f64 * w11;
                out[dp + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Ok(out)
}

/// Bilinearly scales a BGRA frame into the target `TileDimensions`.
pub fn scale_bgra_to_dims(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    target: TileDimensions,
) -> Result<Vec<u8>, MediaError> {
    scale_bgra_frame(src, src_w, src_h, target.width, target.height)
}

#[cfg(test)]
mod tests {
    use super::*;
    use skydive_protocol::validate_frame_size;

    #[test]
    fn cruising_and_inspect_for_fhd() {
        let scaler = TileBudgetScaler::default();
        let plan = scaler.plan(1920, 1080);

        assert!(plan.cruising.total_tiles <= CRUISING_PATCH_BUDGET);
        assert_eq!(plan.cruising.width % 2, 0);
        assert_eq!(plan.cruising.height % 2, 0);
        assert!(validate_frame_size(plan.cruising.width, plan.cruising.height).is_ok());

        let inspect = plan.inspect.expect("FHD 0.78x inspect should exceed cruising");
        assert!(inspect.total_tiles <= INSPECT_PATCH_BUDGET);
        assert!(inspect.width > plan.cruising.width);
        assert!(inspect.height > plan.cruising.height);
        assert_eq!(inspect.width, 1496);
        assert_eq!(inspect.height, 842);
    }

    #[test]
    fn inspect_skipped_when_not_strictly_larger_than_cruising() {
        let scaler = TileBudgetScaler::default();
        let plan = scaler.plan(1024, 768);
        assert_eq!(plan.cruising.width, 1024);
        assert_eq!(plan.cruising.height, 768);
        assert!(plan.inspect.is_none());

        let plan_hd = scaler.plan(1280, 720);
        assert!(plan_hd.cruising.total_tiles <= CRUISING_PATCH_BUDGET);
        assert!(plan_hd.inspect.is_none());
    }

    #[test]
    fn min_reference_uplift_041x_applies_and_caps_at_768() {
        let scaler = TileBudgetScaler::default();

        // Requested 0.20x on FHD gets uplifted to 0.41x -> 786x442 (350 tiles <= 768).
        let dims = scaler.plan_cruising_with_scale(1920, 1080, 0.20);
        assert_eq!(dims.width, 786);
        assert_eq!(dims.height, 442);
        assert!(dims.total_tiles <= CRUISING_PATCH_BUDGET);

        // Requested 0.20x on 5K gets uplifted to 0.41x (2098x1180, 2442 tiles) then capped to <= 768.
        let dims_5k = scaler.plan_cruising_with_scale(5120, 2880, 0.20);
        assert!(dims_5k.total_tiles <= CRUISING_PATCH_BUDGET);
        assert!(validate_frame_size(dims_5k.width, dims_5k.height).is_ok());
    }

    #[test]
    fn inspect_caps_at_2048_and_hard_cap_4096() {
        let scaler = TileBudgetScaler::default();
        let plan = scaler.plan(3840, 2160);
        assert!(plan.cruising.total_tiles <= CRUISING_PATCH_BUDGET);
        let inspect = plan.inspect.expect("4K inspect must be present");
        assert!(inspect.total_tiles <= INSPECT_PATCH_BUDGET);
        assert!(inspect.total_tiles <= HARD_MAX_PATCH_BUDGET);

        // Hard cap clamps user-supplied larger budgets.
        let clamped = TileBudgetScaler::new(9_999, 9_999);
        assert_eq!(clamped.cruising_budget, HARD_MAX_PATCH_BUDGET);
        assert_eq!(clamped.inspect_budget, HARD_MAX_PATCH_BUDGET);
    }

    #[test]
    fn bilinear_scaler_preserves_solid_and_interpolates_gradient() {
        // Solid frame remains identical.
        let solid: Vec<u8> = [10u8, 40, 200, 255].repeat(16 * 12);
        let out = scale_bgra_frame(&solid, 16, 12, 8, 6).unwrap();
        assert_eq!(out.len(), 8 * 6 * 4);
        for px in out.chunks_exact(4) {
            assert_eq!(px, &[10, 40, 200, 255]);
        }

        // 2x2 horizontal gradient downscaled to 1x1 averages all four pixels.
        let grad = vec![
            0, 0, 0, 255, 200, 100, 50, 255, // row 0
            0, 0, 0, 255, 200, 100, 50, 255, // row 1
        ];
        let single = scale_bgra_frame(&grad, 2, 2, 1, 1).unwrap();
        assert_eq!(single, vec![100, 50, 25, 255]);
    }

    #[test]
    fn bilinear_scaler_rejects_bad_sizes() {
        let buf = vec![0u8; 16];
        assert!(scale_bgra_frame(&buf, 2, 2, 0, 2).is_err());
        assert!(scale_bgra_frame(&buf, 3, 2, 2, 2).is_err());
        assert!(scale_bgra_with_stride(&buf, 2, 2, 4, 2, 2).is_err());
    }
}
