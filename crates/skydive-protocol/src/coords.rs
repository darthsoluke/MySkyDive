use crate::error::ProtocolError;
use crate::{
    CRUISING_PATCH_BUDGET, DEFAULT_THUMBNAIL_STRIP_PX, HARD_MAX_PATCH_BUDGET,
    INSPECT_PATCH_BUDGET, MAX_FRAME_DIM_PX, MAX_PATCHES_PER_AXIS, MIN_FRAME_DIM_PX, PATCH_SIZE_PX,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl DisplayBounds {
    pub fn contains(&self, px: f64, py: f64) -> bool {
        px >= self.x && px < self.x + self.width && py >= self.y && py < self.y + self.height
    }

    pub fn clamp_point(&self, px: f64, py: f64) -> (f64, f64) {
        let max_x = (self.x + self.width - 1.0).max(self.x);
        let max_y = (self.y + self.height - 1.0).max(self.y);
        (px.clamp(self.x, max_x), py.clamp(self.y, max_y))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayInfo {
    /// 1-based display index matching View SEI (`1..=255`).
    pub index: u8,
    pub name: String,
    pub bounds: DisplayBounds,
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub scale_factor: f64,
    pub is_primary: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileDimensions {
    pub width: u32,
    pub height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub total_tiles: u32,
}

/// Computes `ceil(w / 32) * ceil(h / 32)`.
pub fn compute_tile_count(width: u32, height: u32) -> (u32, u32, u32) {
    let tx = width.div_ceil(PATCH_SIZE_PX);
    let ty = height.div_ceil(PATCH_SIZE_PX);
    (tx, ty, tx.saturating_mul(ty))
}

/// Validates Skydive's hard `isValidFrameSize` constraint:
/// even dims, `>= 64`, `ceil(dim/32) <= 255`, `tx * ty <= 4096`.
pub fn validate_frame_size(width: u32, height: u32) -> Result<TileDimensions, ProtocolError> {
    if width < MIN_FRAME_DIM_PX || height < MIN_FRAME_DIM_PX {
        return Err(ProtocolError::InvalidFrameDimensions {
            width,
            height,
            reason: format!("must be >= {MIN_FRAME_DIM_PX}px"),
        });
    }
    if width % 2 != 0 || height % 2 != 0 {
        return Err(ProtocolError::InvalidFrameDimensions {
            width,
            height,
            reason: "dimensions must be even integers".into(),
        });
    }
    if width > MAX_FRAME_DIM_PX || height > MAX_FRAME_DIM_PX {
        return Err(ProtocolError::InvalidFrameDimensions {
            width,
            height,
            reason: format!("dimensions must be <= {MAX_FRAME_DIM_PX}px"),
        });
    }
    let (tx, ty, total) = compute_tile_count(width, height);
    if tx > MAX_PATCHES_PER_AXIS || ty > MAX_PATCHES_PER_AXIS {
        return Err(ProtocolError::InvalidFrameDimensions {
            width,
            height,
            reason: format!("tile axis exceeds {MAX_PATCHES_PER_AXIS}"),
        });
    }
    if total > HARD_MAX_PATCH_BUDGET {
        return Err(ProtocolError::InvalidFrameDimensions {
            width,
            height,
            reason: format!("total tiles {total} exceeds hard cap {HARD_MAX_PATCH_BUDGET}"),
        });
    }
    Ok(TileDimensions {
        width,
        height,
        tiles_x: tx,
        tiles_y: ty,
        total_tiles: total,
    })
}

/// Scales `(src_w, src_h)` uniformly into the largest even dimensions fitting `patch_budget` 32x32 tiles.
pub fn scale_to_patch_budget(src_w: u32, src_h: u32, patch_budget: u32) -> TileDimensions {
    let budget = patch_budget.min(HARD_MAX_PATCH_BUDGET).max(4);
    let src_w = src_w.max(MIN_FRAME_DIM_PX);
    let src_h = src_h.max(MIN_FRAME_DIM_PX);

    let (tx0, ty0, total0) = compute_tile_count(src_w, src_h);
    if src_w % 2 == 0
        && src_h % 2 == 0
        && tx0 <= MAX_PATCHES_PER_AXIS
        && ty0 <= MAX_PATCHES_PER_AXIS
        && total0 <= budget
    {
        return TileDimensions {
            width: src_w,
            height: src_h,
            tiles_x: tx0,
            tiles_y: ty0,
            total_tiles: total0,
        };
    }

    let mut scale = (budget as f64 / total0.max(1) as f64).sqrt().min(1.0);
    // Refine downwards until tile count fits budget exactly.
    for _ in 0..200 {
        let mut w = ((src_w as f64 * scale).floor() as u32).max(MIN_FRAME_DIM_PX);
        let mut h = ((src_h as f64 * scale).floor() as u32).max(MIN_FRAME_DIM_PX);
        w &= !1;
        h &= !1;
        let (tx, ty, total) = compute_tile_count(w, h);
        if tx <= MAX_PATCHES_PER_AXIS && ty <= MAX_PATCHES_PER_AXIS && total <= budget {
            return TileDimensions {
                width: w,
                height: h,
                tiles_x: tx,
                tiles_y: ty,
                total_tiles: total,
            };
        }
        scale *= 0.985;
    }

    TileDimensions {
        width: 64,
        height: 64,
        tiles_x: 2,
        tiles_y: 2,
        total_tiles: 4,
    }
}

pub fn cruising_dimensions(src_w: u32, src_h: u32) -> TileDimensions {
    scale_to_patch_budget(src_w, src_h, CRUISING_PATCH_BUDGET)
}

pub fn inspect_dimensions(src_w: u32, src_h: u32) -> TileDimensions {
    scale_to_patch_budget(src_w, src_h, INSPECT_PATCH_BUDGET)
}

/// Exact Skydive H.264 target bitrate formula:
/// `round(max(4 * W * H, 500_000) * max(fps, 60.0) / 60.0 * quality)`.
pub fn compute_target_bitrate_bps(width: u32, height: u32, fps: f64, quality: f64) -> u64 {
    let base = (4_u64.saturating_mul(width as u64).saturating_mul(height as u64)).max(500_000);
    let fps_factor = fps.max(60.0) / 60.0;
    let q = quality.clamp(0.1, 4.0);
    (base as f64 * fps_factor * q).round() as u64
}

/// Converts a picture-pixel point `(px, py)` inside the active view rectangle into desktop logical points.
pub fn picture_to_desktop(
    picture_x: f64,
    picture_y: f64,
    active_picture_w: f64,
    active_picture_h: f64,
    bounds: DisplayBounds,
) -> (f64, f64) {
    let sx = if active_picture_w > 0.0 {
        bounds.width / active_picture_w
    } else {
        1.0
    };
    let sy = if active_picture_h > 0.0 {
        bounds.height / active_picture_h
    } else {
        1.0
    };
    (bounds.x + picture_x * sx, bounds.y + picture_y * sy)
}

/// Converts a desktop logical point `(dx, dy)` back into encoded picture pixels.
pub fn desktop_to_picture(
    desktop_x: f64,
    desktop_y: f64,
    active_picture_w: f64,
    active_picture_h: f64,
    bounds: DisplayBounds,
) -> (f64, f64) {
    let sx = if bounds.width > 0.0 {
        active_picture_w / bounds.width
    } else {
        1.0
    };
    let sy = if bounds.height > 0.0 {
        active_picture_h / bounds.height
    } else {
        1.0
    };
    ((desktop_x - bounds.x) * sx, (desktop_y - bounds.y) * sy)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThumbnailPlacement {
    pub display_index: u8,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl ThumbnailPlacement {
    pub fn contains(&self, px: f64, py: f64) -> bool {
        px >= self.x as f64
            && px < (self.x + self.width) as f64
            && py >= self.y as f64
            && py < (self.y + self.height) as f64
    }
}

/// Exact Skydive thumbnail strip layout (default `strip = 112.0 px`).
pub fn compute_thumbnail_strip(
    displays: &[DisplayInfo],
    main_w: u32,
    main_h: u32,
    strip_px: f64,
) -> Vec<ThumbnailPlacement> {
    if displays.len() <= 1 {
        return Vec::new();
    }
    let strip = if strip_px > 0.0 {
        strip_px
    } else {
        DEFAULT_THUMBNAIL_STRIP_PX
    };
    let vertical_strip = main_w >= main_h; // landscape main -> strip on right; portrait -> bottom
    let side = if vertical_strip {
        main_h as f64
    } else {
        main_w as f64
    };
    let n = displays.len() as f64;
    let slot = (side / n).floor().min(strip).max(1.0);
    let gap = (slot * 0.125)
        .floor()
        .min((strip * 12.0 / 112.0).round());
    let box_sz = (slot - gap).max(1.0);

    let mut placements = Vec::with_capacity(displays.len());
    for (i, d) in displays.iter().enumerate() {
        let max_dim = d.bounds.width.max(d.bounds.height).max(1.0);
        let scale = box_sz / max_dim;
        let tw = (d.bounds.width * scale).round().max(1.0) as u32;
        let th = (d.bounds.height * scale).round().max(1.0) as u32;
        let offset = (i as f64 * slot).round() as u32;
        let (x, y) = if vertical_strip {
            (main_w + ((strip - tw as f64) / 2.0).max(0.0).round() as u32, offset)
        } else {
            (offset, main_h + ((strip - th as f64) / 2.0).max(0.0).round() as u32)
        };
        placements.push(ThumbnailPlacement {
            display_index: d.index,
            x,
            y,
            width: tw,
            height: th,
        });
    }
    placements
}

/// Builds the standard Skydive context header string instructing the model on picture-vs-desktop scaling.
pub fn build_context_header(
    picture_w: u32,
    picture_h: u32,
    active_bounds: DisplayBounds,
    cursor_preset: &str,
    custom_instructions: Option<&str>,
) -> String {
    let span_x = 100.0 * active_bounds.width / picture_w.max(1) as f64;
    let mut s = format!(
        "Screen: {picture_w}x{picture_h}. Coordinates are pixels in the image.\n\
         Scale: 100 picture pixels span {span_x:.2} desktop points.\n\
         Cursor motion\n\
         The Cursor speed preset at session start is {cursor_preset}. Use move X,Y [SPEED]. Omit SPEED to use the current preset. \
         Balanced and deliberate use 5200 / 2600 desktop points per second. Ordinary moves on a local capture target use logarithmic timing calibrated to those rates at 600 points. Fast moves immediately."
    );
    if let Some(custom) = custom_instructions {
        if !custom.trim().is_empty() {
            s.push_str("\n\nUser's custom instructions:\n");
            s.push_str(custom.trim());
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fhd_fits_2048_budget_1_to_1() {
        let dims = inspect_dimensions(1920, 1080);
        assert_eq!(dims.width, 1920);
        assert_eq!(dims.height, 1080);
        assert_eq!(dims.tiles_x, 60);
        assert_eq!(dims.tiles_y, 34);
        assert_eq!(dims.total_tiles, 2040);
    }

    #[test]
    fn cruising_budget_respects_768() {
        let dims = cruising_dimensions(2560, 1440);
        assert!(dims.total_tiles <= 768);
        assert_eq!(dims.width % 2, 0);
        assert_eq!(dims.height % 2, 0);
        assert!(validate_frame_size(dims.width, dims.height).is_ok());
    }

    #[test]
    fn bitrate_formula_matches_spec() {
        assert_eq!(compute_target_bitrate_bps(1920, 1080, 60.0, 1.0), 8_294_400);
        assert_eq!(compute_target_bitrate_bps(1280, 720, 30.0, 1.0), 3_686_400);
        assert_eq!(compute_target_bitrate_bps(100, 100, 30.0, 1.0), 500_000);
    }

    #[test]
    fn dual_coord_roundtrip() {
        let bounds = DisplayBounds {
            x: 1920.0,
            y: 0.0,
            width: 2560.0,
            height: 1440.0,
        };
        let (dx, dy) = picture_to_desktop(960.0, 540.0, 1920.0, 1080.0, bounds);
        assert!((dx - 3200.0).abs() < 1e-6);
        assert!((dy - 720.0).abs() < 1e-6);
        let (px, py) = desktop_to_picture(dx, dy, 1920.0, 1080.0, bounds);
        assert!((px - 960.0).abs() < 1e-6);
        assert!((py - 540.0).abs() < 1e-6);
    }
}
