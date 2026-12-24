use crate::capture::FrameBuffer;
use crate::sei::ViewSei;
use crate::tile_scaler::scale_bgra_frame;
use crate::MediaError;
use serde::{Deserialize, Serialize};
use skydive_protocol::{
    compute_thumbnail_strip, DisplayInfo, ThumbnailPlacement, DEFAULT_THUMBNAIL_STRIP_PX,
};
use std::time::{Duration, Instant};

/// Alias for a captured display frame in tightly packed BGRA layout.
pub type CapturedDisplayFrame = FrameBuffer;

/// Default grace margin after a display layout switch during which actions are fenced.
pub const DEFAULT_DISPLAY_FENCE_GRACE: Duration = Duration::from_millis(50);

/// BGRA color used to highlight the display thumbnail containing the physical cursor.
const CURSOR_HIGHLIGHT_RED_BGRA: [u8; 4] = [0, 0, 255, 255];

/// Result of compositing one or more displays into a single video frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositedFrame {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    /// 1-based display index currently shown in the main view (may differ from cursor display during `peek`).
    pub active_display: u8,
    /// 1-based display index holding the physical cursor, or `0` when unknown.
    pub cursor_display: u8,
    pub cursor_x: i32,
    pub cursor_y: i32,
    pub main_width: u32,
    pub main_height: u32,
    /// `true` when thumbnails are laid out vertically on the right (landscape main view).
    pub strip_vertical: bool,
    pub strip_px: u32,
    pub thumbnails: Vec<ThumbnailPlacement>,
    pub layout_epoch: u64,
    pub ntp_ms: u64,
    pub submit_mono_us: u64,
    pub display_time_us: i64,
}

impl CompositedFrame {
    /// Builds a matching `ViewSei` describing the composited frame's active view and cursor.
    pub fn to_view_sei(&self) -> Option<ViewSei> {
        ViewSei::new(
            self.active_display,
            self.cursor_display,
            self.cursor_x,
            self.cursor_y,
        )
        .ok()
    }
}

/// Composites N `CapturedDisplayFrame` BGRA buffers into a single stream frame:
/// active display as main view, plus a `112.0 px` thumbnail strip on the right
/// (landscape) or bottom (portrait), red highlight border around the display
/// containing the physical cursor, optional software cursor overlay, and `peek()`
/// view switching without moving the OS cursor.
#[derive(Debug, Clone)]
pub struct MultiDisplayCompositor {
    strip_px: f64,
    active_display: u8,
    draw_software_cursor: bool,
    border_thickness_px: u32,
    background_bgra: [u8; 4],
    layout_epoch: u64,
    last_display_ids: Vec<u8>,
}

impl Default for MultiDisplayCompositor {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiDisplayCompositor {
    pub fn new() -> Self {
        Self {
            strip_px: DEFAULT_THUMBNAIL_STRIP_PX,
            active_display: 1,
            draw_software_cursor: false,
            border_thickness_px: 3,
            background_bgra: [18, 18, 20, 255],
            layout_epoch: 0,
            last_display_ids: Vec::new(),
        }
    }

    pub fn with_strip_px(mut self, strip_px: f64) -> Self {
        self.strip_px = if strip_px > 0.0 {
            strip_px
        } else {
            DEFAULT_THUMBNAIL_STRIP_PX
        };
        self
    }

    pub fn with_software_cursor(mut self, enabled: bool) -> Self {
        self.draw_software_cursor = enabled;
        self
    }

    pub fn with_border_thickness(mut self, thickness_px: u32) -> Self {
        self.border_thickness_px = thickness_px.max(1);
        self
    }

    pub fn active_display(&self) -> u8 {
        self.active_display
    }

    pub fn layout_epoch(&self) -> u64 {
        self.layout_epoch
    }

    /// Switches the main view to `display_index` without moving the physical OS cursor.
    /// Returns the resulting `layout_epoch`.
    pub fn peek(&mut self, display_index: u8, available: &[DisplayInfo]) -> Result<u8, MediaError> {
        if !available.iter().any(|d| d.index == display_index) {
            return Err(MediaError::DisplayNotFound(display_index));
        }
        if self.active_display != display_index {
            self.active_display = display_index;
            self.layout_epoch = self.layout_epoch.saturating_add(1);
        }
        Ok(self.active_display)
    }

    /// Directly sets the active display index, bumping `layout_epoch` if it changes.
    pub fn set_active_display(&mut self, display_index: u8) -> u64 {
        if self.active_display != display_index {
            self.active_display = display_index;
            self.layout_epoch = self.layout_epoch.saturating_add(1);
        }
        self.layout_epoch
    }

    /// Composites `frames` according to `displays`, highlighting `cursor_display` with a red border.
    pub fn composite(
        &mut self,
        displays: &[DisplayInfo],
        frames: &[CapturedDisplayFrame],
        cursor_display: u8,
        cursor_pos: Option<(i32, i32)>,
    ) -> Result<CompositedFrame, MediaError> {
        if displays.is_empty() || frames.is_empty() {
            return Err(MediaError::EmptyDisplayList);
        }

        let current_ids: Vec<u8> = displays.iter().map(|d| d.index).collect();
        if !self.last_display_ids.is_empty() && self.last_display_ids != current_ids {
            self.layout_epoch = self.layout_epoch.saturating_add(1);
        }
        self.last_display_ids = current_ids;

        let active_frame = match frames.iter().find(|f| f.display_index == self.active_display) {
            Some(f) => f,
            None => {
                let fallback = &frames[0];
                if self.active_display != fallback.display_index {
                    self.active_display = fallback.display_index;
                    self.layout_epoch = self.layout_epoch.saturating_add(1);
                }
                fallback
            }
        };

        let main_w = active_frame.width;
        let main_h = active_frame.height;
        let expected_main = (main_w as usize) * (main_h as usize) * 4;
        if active_frame.pixels.len() != expected_main {
            return Err(MediaError::InvalidBufferSize {
                expected: expected_main,
                actual: active_frame.pixels.len(),
            });
        }

        let multi = displays.len() > 1;
        let strip_vertical = main_w >= main_h;
        let strip_u32 = if multi {
            self.strip_px.round().max(1.0) as u32
        } else {
            0
        };

        let (canvas_w, canvas_h) = if !multi {
            (main_w, main_h)
        } else if strip_vertical {
            (main_w + strip_u32, main_h)
        } else {
            (main_w, main_h + strip_u32)
        };

        let mut canvas = vec![0u8; (canvas_w as usize) * (canvas_h as usize) * 4];
        for px in canvas.chunks_exact_mut(4) {
            px.copy_from_slice(&self.background_bgra);
        }

        blit_bgra(&mut canvas, canvas_w, canvas_h, &active_frame.pixels, main_w, main_h, 0, 0);

        let effective_cursor_pos = cursor_pos
            .or_else(|| {
                frames
                    .iter()
                    .find(|f| f.display_index == cursor_display)
                    .and_then(|f| f.cursor_pos)
            })
            .unwrap_or((0, 0));

        let thumbnails = if multi {
            compute_thumbnail_strip(displays, main_w, main_h, self.strip_px)
        } else {
            Vec::new()
        };

        for placement in &thumbnails {
            if let Some(frame) = frames
                .iter()
                .find(|f| f.display_index == placement.display_index)
            {
                let scaled = scale_bgra_frame(
                    &frame.pixels,
                    frame.width,
                    frame.height,
                    placement.width,
                    placement.height,
                )?;
                blit_bgra(
                    &mut canvas,
                    canvas_w,
                    canvas_h,
                    &scaled,
                    placement.width,
                    placement.height,
                    placement.x,
                    placement.y,
                );

                if self.draw_software_cursor && placement.display_index == cursor_display {
                    let tx = placement.x
                        + ((effective_cursor_pos.0.max(0) as f64 / frame.width.max(1) as f64)
                            * placement.width as f64)
                            .round() as u32;
                    let ty = placement.y
                        + ((effective_cursor_pos.1.max(0) as f64 / frame.height.max(1) as f64)
                            * placement.height as f64)
                            .round() as u32;
                    draw_cursor_dot(&mut canvas, canvas_w, canvas_h, tx as i32, ty as i32);
                }
            }

            if placement.display_index == cursor_display {
                draw_rect_border(
                    &mut canvas,
                    canvas_w,
                    canvas_h,
                    placement.x,
                    placement.y,
                    placement.width,
                    placement.height,
                    self.border_thickness_px,
                    CURSOR_HIGHLIGHT_RED_BGRA,
                );
            }
        }

        if self.draw_software_cursor && self.active_display == cursor_display {
            draw_arrow_cursor(
                &mut canvas,
                canvas_w,
                canvas_h,
                effective_cursor_pos.0,
                effective_cursor_pos.1,
            );
        }

        Ok(CompositedFrame {
            width: canvas_w,
            height: canvas_h,
            pixels: canvas,
            active_display: self.active_display,
            cursor_display,
            cursor_x: effective_cursor_pos.0,
            cursor_y: effective_cursor_pos.1,
            main_width: main_w,
            main_height: main_h,
            strip_vertical,
            strip_px: strip_u32,
            thumbnails,
            layout_epoch: self.layout_epoch,
            ntp_ms: active_frame.ntp_ms,
            submit_mono_us: active_frame.submit_mono_us,
            display_time_us: active_frame.display_time_us,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_bgra(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    ox: u32,
    oy: u32,
) {
    let copy_w = src_w.min(dst_w.saturating_sub(ox)) as usize;
    let copy_h = src_h.min(dst_h.saturating_sub(oy)) as usize;
    let row_bytes = copy_w * 4;
    for y in 0..copy_h {
        let s_off = y * src_w as usize * 4;
        let d_off = ((oy as usize + y) * dst_w as usize + ox as usize) * 4;
        dst[d_off..d_off + row_bytes].copy_from_slice(&src[s_off..s_off + row_bytes]);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rect_border(
    canvas: &mut [u8],
    canvas_w: u32,
    canvas_h: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    thickness: u32,
    color: [u8; 4],
) {
    if w == 0 || h == 0 {
        return;
    }
    let t = thickness.min(w.div_ceil(2)).min(h.div_ceil(2));
    let x_end = (x + w).min(canvas_w);
    let y_end = (y + h).min(canvas_h);

    for py in y..y_end {
        let in_y_border = py < y + t || py + t >= y_end;
        for px in x..x_end {
            let in_x_border = px < x + t || px + t >= x_end;
            if in_x_border || in_y_border {
                let off = (py as usize * canvas_w as usize + px as usize) * 4;
                canvas[off..off + 4].copy_from_slice(&color);
            }
        }
    }
}

fn draw_pixel(canvas: &mut [u8], w: u32, h: u32, x: i32, y: i32, color: [u8; 4]) {
    if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
        return;
    }
    let off = (y as usize * w as usize + x as usize) * 4;
    canvas[off..off + 4].copy_from_slice(&color);
}

fn draw_cursor_dot(canvas: &mut [u8], w: u32, h: u32, cx: i32, cy: i32) {
    let white = [255, 255, 255, 255];
    let black = [0, 0, 0, 255];
    for dy in -2..=2 {
        for dx in -2..=2 {
            let d2 = dx * dx + dy * dy;
            if d2 <= 1 {
                draw_pixel(canvas, w, h, cx + dx, cy + dy, white);
            } else if d2 <= 4 {
                draw_pixel(canvas, w, h, cx + dx, cy + dy, black);
            }
        }
    }
}

fn draw_arrow_cursor(canvas: &mut [u8], w: u32, h: u32, cx: i32, cy: i32) {
    // 10x14 classic arrow bitmap: 0 = transparent, 1 = black outline, 2 = white fill.
    const BITMAP: [&str; 14] = [
        "1000000000",
        "1100000000",
        "1210000000",
        "1221000000",
        "1222100000",
        "1222210000",
        "1222221000",
        "1222222100",
        "1222222210",
        "1222211111",
        "1212210000",
        "1101221000",
        "1001221000",
        "0000110000",
    ];
    let black = [0, 0, 0, 255];
    let white = [255, 255, 255, 255];
    for (dy, row) in BITMAP.iter().enumerate() {
        for (dx, ch) in row.bytes().enumerate() {
            match ch {
                b'1' => draw_pixel(canvas, w, h, cx + dx as i32, cy + dy as i32, black),
                b'2' => draw_pixel(canvas, w, h, cx + dx as i32, cy + dy as i32, white),
                _ => {}
            }
        }
    }
}

/// Decision returned by `DisplayFrameFence` when validating an incoming action.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FenceDecision {
    Allow,
    /// Action targeted an old display index or layout epoch.
    BlockStaleLayout,
    /// Action was generated from a frame captured before the most recent layout switch.
    BlockStaleFrame,
    /// Action arrived within the configurable post-switch grace margin (default `50 ms`).
    BlockGraceMargin,
}

impl FenceDecision {
    pub fn is_allowed(self) -> bool {
        matches!(self, Self::Allow)
    }
}

/// Blocks stale actions emitted for an old display layout during display switching,
/// enforcing a configurable grace margin (default `50 ms`).
#[derive(Debug, Clone)]
pub struct DisplayFrameFence {
    current_epoch: u64,
    active_display: u8,
    last_switch_at: Option<Instant>,
    grace: Duration,
}

impl Default for DisplayFrameFence {
    fn default() -> Self {
        Self::new()
    }
}

impl DisplayFrameFence {
    pub fn new() -> Self {
        Self::with_grace(DEFAULT_DISPLAY_FENCE_GRACE)
    }

    pub fn with_grace(grace: Duration) -> Self {
        Self {
            current_epoch: 0,
            active_display: 1,
            last_switch_at: None,
            grace,
        }
    }

    pub fn grace(&self) -> Duration {
        self.grace
    }

    pub fn current_epoch(&self) -> u64 {
        self.current_epoch
    }

    pub fn active_display(&self) -> u8 {
        self.active_display
    }

    /// Records a display layout switch at `now`, advancing the epoch and starting the grace window.
    pub fn record_layout_change(&mut self, active_display: u8, now: Instant) -> u64 {
        self.current_epoch = self.current_epoch.saturating_add(1);
        self.active_display = active_display;
        self.last_switch_at = Some(now);
        self.current_epoch
    }

    /// Checks whether an action tagged with `(action_epoch, action_display)` may execute at `now`.
    pub fn check_action(
        &self,
        action_epoch: u64,
        action_display: u8,
        now: Instant,
    ) -> FenceDecision {
        if action_epoch != self.current_epoch || action_display != self.active_display {
            return FenceDecision::BlockStaleLayout;
        }
        if let Some(switch_at) = self.last_switch_at {
            if now.saturating_duration_since(switch_at) < self.grace {
                return FenceDecision::BlockGraceMargin;
            }
        }
        FenceDecision::Allow
    }

    /// Checks an action originating from a specific frame captured at `frame_captured_at`.
    pub fn check_action_for_frame(
        &self,
        frame_captured_at: Instant,
        action_epoch: u64,
        action_display: u8,
        now: Instant,
    ) -> FenceDecision {
        if action_epoch != self.current_epoch || action_display != self.active_display {
            return FenceDecision::BlockStaleLayout;
        }
        if let Some(switch_at) = self.last_switch_at {
            if frame_captured_at < switch_at {
                return FenceDecision::BlockStaleFrame;
            }
            if now.saturating_duration_since(switch_at) < self.grace {
                return FenceDecision::BlockGraceMargin;
            }
        }
        FenceDecision::Allow
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skydive_protocol::DisplayBounds;

    fn solid_frame(index: u8, w: u32, h: u32, bgra: [u8; 4]) -> CapturedDisplayFrame {
        CapturedDisplayFrame::new(
            index,
            w,
            h,
            bgra.repeat((w * h) as usize),
            1_000,
            2_000,
            Some(2_000),
            None,
        )
        .unwrap()
    }

    fn display(index: u8, x: f64, y: f64, w: u32, h: u32, primary: bool) -> DisplayInfo {
        DisplayInfo {
            index,
            name: format!("DISP-{index}"),
            bounds: DisplayBounds {
                x,
                y,
                width: w as f64,
                height: h as f64,
            },
            pixel_width: w,
            pixel_height: h,
            scale_factor: 1.0,
            is_primary: primary,
        }
    }

    fn px_at(buf: &[u8], w: u32, x: u32, y: u32) -> [u8; 4] {
        let off = (y as usize * w as usize + x as usize) * 4;
        [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
    }

    #[test]
    fn landscape_strip_on_right_red_cursor_border_and_peek() {
        let displays = vec![
            display(1, 0.0, 0.0, 320, 180, true),
            display(2, 320.0, 0.0, 320, 180, false),
        ];
        let frames = vec![
            solid_frame(1, 320, 180, [255, 0, 0, 255]), // blue
            solid_frame(2, 320, 180, [0, 255, 0, 255]), // green
        ];

        let mut comp = MultiDisplayCompositor::new().with_software_cursor(true);
        // Peek display 2 while physical cursor remains on display 1.
        comp.peek(2, &displays).unwrap();
        assert_eq!(comp.active_display(), 2);

        let out = comp.composite(&displays, &frames, 1, Some((50, 40))).unwrap();
        assert!(out.strip_vertical);
        assert_eq!(out.width, 320 + 112);
        assert_eq!(out.height, 180);
        assert_eq!(out.active_display, 2);
        assert_eq!(out.cursor_display, 1);
        assert_eq!(out.thumbnails.len(), 2);

        // Main view shows peeked display 2 (green).
        assert_eq!(px_at(&out.pixels, out.width, 10, 10), [0, 255, 0, 255]);

        // Display 1 thumbnail border is red (cursor display).
        let t1 = out.thumbnails.iter().find(|t| t.display_index == 1).unwrap();
        assert!(t1.x >= 320);
        assert_eq!(px_at(&out.pixels, out.width, t1.x, t1.y), CURSOR_HIGHLIGHT_RED_BGRA);

        // Display 2 thumbnail border is NOT red (still green).
        let t2 = out.thumbnails.iter().find(|t| t.display_index == 2).unwrap();
        assert_eq!(px_at(&out.pixels, out.width, t2.x, t2.y), [0, 255, 0, 255]);

        // ViewSei encodes peeked view=2 and physical cursor_display=1 separately.
        let sei = out.to_view_sei().unwrap();
        assert_eq!(sei.view, 2);
        assert_eq!(sei.cursor_display, 1);
        assert_eq!(sei.cursor_x, 50);
        assert_eq!(sei.cursor_y, 40);
    }

    #[test]
    fn portrait_strip_on_bottom() {
        let displays = vec![
            display(1, 0.0, 0.0, 180, 320, true),
            display(2, 180.0, 0.0, 180, 320, false),
        ];
        let frames = vec![
            solid_frame(1, 180, 320, [200, 100, 50, 255]),
            solid_frame(2, 180, 320, [50, 100, 200, 255]),
        ];

        let mut comp = MultiDisplayCompositor::new();
        let out = comp.composite(&displays, &frames, 2, Some((10, 10))).unwrap();
        assert!(!out.strip_vertical);
        assert_eq!(out.width, 180);
        assert_eq!(out.height, 320 + 112);
        for t in &out.thumbnails {
            assert!(t.y >= 320);
        }
    }

    #[test]
    fn single_display_has_no_strip() {
        let displays = vec![display(1, 0.0, 0.0, 160, 120, true)];
        let frames = vec![solid_frame(1, 160, 120, [10, 20, 30, 255])];
        let mut comp = MultiDisplayCompositor::new();
        let out = comp.composite(&displays, &frames, 1, None).unwrap();
        assert_eq!(out.width, 160);
        assert_eq!(out.height, 120);
        assert_eq!(out.strip_px, 0);
        assert!(out.thumbnails.is_empty());
    }

    #[test]
    fn display_frame_fence_enforces_layout_and_50ms_grace_margin() {
        let t0 = Instant::now();
        let mut fence = DisplayFrameFence::new();
        assert_eq!(fence.grace(), Duration::from_millis(50));
        assert!(fence.check_action(0, 1, t0).is_allowed());

        let new_epoch = fence.record_layout_change(2, t0);
        assert_eq!(new_epoch, 1);

        // Old layout is always blocked.
        assert_eq!(
            fence.check_action(0, 1, t0 + Duration::from_millis(10)),
            FenceDecision::BlockStaleLayout
        );
        assert_eq!(
            fence.check_action(0, 1, t0 + Duration::from_millis(200)),
            FenceDecision::BlockStaleLayout
        );

        // New layout within 50 ms grace margin is blocked.
        assert_eq!(
            fence.check_action(1, 2, t0 + Duration::from_millis(25)),
            FenceDecision::BlockGraceMargin
        );

        // New layout at or after 50 ms grace margin is allowed.
        assert_eq!(
            fence.check_action(1, 2, t0 + Duration::from_millis(50)),
            FenceDecision::Allow
        );

        // Frame captured before switch is blocked even after grace margin expires.
        let before = t0 - Duration::from_millis(5);
        assert_eq!(
            fence.check_action_for_frame(before, 1, 2, t0 + Duration::from_millis(100)),
            FenceDecision::BlockStaleFrame
        );
        assert_eq!(
            fence.check_action_for_frame(t0, 1, 2, t0 + Duration::from_millis(100)),
            FenceDecision::Allow
        );
    }
}
