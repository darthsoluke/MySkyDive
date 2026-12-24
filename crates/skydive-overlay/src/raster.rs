use crate::color::Rgba;
use crate::OverlayError;

/// Visual state for the on-screen AI cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CursorState {
    #[default]
    Idle,
    Listening,
    Thinking,
    Working,
    Paused,
    Error,
    Done,
}

impl CursorState {
    pub fn accent_color(self) -> Rgba {
        match self {
            CursorState::Idle => Rgba::PRIMARY,
            CursorState::Listening => Rgba::CYAN,
            CursorState::Thinking => Rgba::PURPLE,
            CursorState::Working => Rgba::BLUE,
            CursorState::Paused => Rgba::ORANGE,
            CursorState::Error => Rgba::RED,
            CursorState::Done => Rgba::GREEN,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            CursorState::Idle => "idle",
            CursorState::Listening => "listening",
            CursorState::Thinking => "thinking",
            CursorState::Working => "working",
            CursorState::Paused => "paused",
            CursorState::Error => "error",
            CursorState::Done => "done",
        }
    }
}

/// Pure-Rust software RGBA framebuffer used for headless testing and Win32 layered upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaCanvas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl RgbaCanvas {
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .expect("canvas dimensions overflow usize");
        Self {
            width,
            height,
            pixels: vec![0; len],
        }
    }

    pub fn try_new(width: u32, height: u32) -> Result<Self, OverlayError> {
        if width == 0 || height == 0 {
            return Err(OverlayError::InvalidDimensions { width, height });
        }
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or(OverlayError::InvalidDimensions { width, height })?;
        Ok(Self {
            width,
            height,
            pixels: vec![0; len],
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.pixels
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.pixels
    }

    #[inline]
    fn idx(&self, x: i32, y: i32) -> Option<usize> {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return None;
        }
        Some(((y as usize) * (self.width as usize) + (x as usize)) * 4)
    }

    #[inline]
    pub fn get_pixel(&self, x: i32, y: i32) -> Option<Rgba> {
        let i = self.idx(x, y)?;
        Some(Rgba::new(
            self.pixels[i],
            self.pixels[i + 1],
            self.pixels[i + 2],
            self.pixels[i + 3],
        ))
    }

    #[inline]
    pub fn set_pixel(&mut self, x: i32, y: i32, color: Rgba) {
        if let Some(i) = self.idx(x, y) {
            self.pixels[i] = color.r;
            self.pixels[i + 1] = color.g;
            self.pixels[i + 2] = color.b;
            self.pixels[i + 3] = color.a;
        }
    }

    #[inline]
    pub fn blend_pixel(&mut self, x: i32, y: i32, color: Rgba) {
        if color.a == 0 {
            return;
        }
        if let Some(i) = self.idx(x, y) {
            let dst = Rgba::new(
                self.pixels[i],
                self.pixels[i + 1],
                self.pixels[i + 2],
                self.pixels[i + 3],
            );
            let out = color.blend_over(dst);
            self.pixels[i] = out.r;
            self.pixels[i + 1] = out.g;
            self.pixels[i + 2] = out.b;
            self.pixels[i + 3] = out.a;
        }
    }

    #[inline]
    pub fn blend_pixel_multiply(&mut self, x: i32, y: i32, color: Rgba) {
        if color.a == 0 {
            return;
        }
        if let Some(i) = self.idx(x, y) {
            let dst = Rgba::new(
                self.pixels[i],
                self.pixels[i + 1],
                self.pixels[i + 2],
                self.pixels[i + 3],
            );
            let out = color.blend_multiply_over(dst);
            self.pixels[i] = out.r;
            self.pixels[i + 1] = out.g;
            self.pixels[i + 2] = out.b;
            self.pixels[i + 3] = out.a;
        }
    }

    #[inline]
    pub fn blend_pixel_coverage(&mut self, x: i32, y: i32, color: Rgba, coverage: f32) {
        if coverage <= 0.0 || color.a == 0 {
            return;
        }
        self.blend_pixel(x, y, color.scale_alpha(coverage));
    }

    pub fn clear(&mut self, color: Rgba) {
        if color == Rgba::TRANSPARENT {
            self.pixels.fill(0);
            return;
        }
        for px in self.pixels.chunks_exact_mut(4) {
            px[0] = color.r;
            px[1] = color.g;
            px[2] = color.b;
            px[3] = color.a;
        }
    }

    /// Composite `src` over `self` at top-left offset `(dst_x, dst_y)`.
    pub fn blit_over(&mut self, src: &RgbaCanvas, dst_x: i32, dst_y: i32) {
        let sx_start = (-dst_x).max(0);
        let sy_start = (-dst_y).max(0);
        let sx_end = (src.width as i32).min(self.width as i32 - dst_x);
        let sy_end = (src.height as i32).min(self.height as i32 - dst_y);
        if sx_start >= sx_end || sy_start >= sy_end {
            return;
        }
        for sy in sy_start..sy_end {
            let dy = dst_y + sy;
            for sx in sx_start..sx_end {
                let si = ((sy as usize) * (src.width as usize) + (sx as usize)) * 4;
                let a = src.pixels[si + 3];
                if a == 0 {
                    continue;
                }
                let c = Rgba::new(
                    src.pixels[si],
                    src.pixels[si + 1],
                    src.pixels[si + 2],
                    a,
                );
                self.blend_pixel(dst_x + sx, dy, c);
            }
        }
    }

    /// Copy a sub-rectangle `[x0..x1, y0..y1]` into a new canvas (out-of-bounds areas stay transparent).
    pub fn copy_rect(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> RgbaCanvas {
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);
        let w = (max_x - min_x).max(1) as u32;
        let h = (max_y - min_y).max(1) as u32;
        let mut out = RgbaCanvas::new(w, h);
        for dy in 0..h as i32 {
            let sy = min_y + dy;
            for dx in 0..w as i32 {
                let sx = min_x + dx;
                if let Some(px) = self.get_pixel(sx, sy) {
                    out.set_pixel(dx, dy, px);
                }
            }
        }
        out
    }

    /// Clear all pixels inside `[x0..x1, y0..y1]` to transparent.
    pub fn erase_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let min_x = x0.min(x1).max(0);
        let max_x = x0.max(x1).min(self.width as i32);
        let min_y = y0.min(y1).max(0);
        let max_y = y0.max(y1).min(self.height as i32);
        for y in min_y..max_y {
            for x in min_x..max_x {
                self.set_pixel(x, y, Rgba::TRANSPARENT);
            }
        }
    }

    /// Attenuate or clear pixels inside a circular eraser brush.
    pub fn erase_disc(&mut self, cx: f64, cy: f64, radius: f64, strength: f32) {
        let r = radius.max(0.5);
        let min_x = ((cx - r - 1.0).floor() as i32).max(0);
        let max_x = ((cx + r + 1.0).ceil() as i32).min(self.width as i32 - 1);
        let min_y = ((cy - r - 1.0).floor() as i32).max(0);
        let max_y = ((cy + r + 1.0).ceil() as i32).min(self.height as i32 - 1);
        let strength = strength.clamp(0.0, 1.0);
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let dx = x as f64 + 0.5 - cx;
                let dy = y as f64 + 0.5 - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                let cov = (r + 0.5 - dist).clamp(0.0, 1.0) as f32 * strength;
                if cov <= 0.0 {
                    continue;
                }
                if let Some(i) = self.idx(x, y) {
                    let old_a = self.pixels[i + 3] as f32;
                    let new_a = (old_a * (1.0 - cov)).round().clamp(0.0, 255.0) as u8;
                    self.pixels[i + 3] = new_a;
                    if new_a == 0 {
                        self.pixels[i] = 0;
                        self.pixels[i + 1] = 0;
                        self.pixels[i + 2] = 0;
                    }
                }
            }
        }
    }

    /// Convert framebuffer to premultiplied BGRA byte vector for Win32 `UpdateLayeredWindow`.
    pub fn to_premultiplied_bgra(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.pixels.len()];
        for (src, dst) in self.pixels.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
            let bgra = Rgba::new(src[0], src[1], src[2], src[3]).to_premultiplied_bgra();
            dst.copy_from_slice(&bgra);
        }
        out
    }

    /// Count pixels with `alpha > 0` inside `[x0..x1, y0..y1]`.
    pub fn count_visible_in_rect(&self, x0: i32, y0: i32, x1: i32, y1: i32) -> usize {
        let min_x = x0.min(x1).max(0);
        let max_x = x0.max(x1).min(self.width as i32);
        let min_y = y0.min(y1).max(0);
        let max_y = y0.max(y1).min(self.height as i32);
        let mut count = 0;
        for y in min_y..max_y {
            for x in min_x..max_x {
                if let Some(px) = self.get_pixel(x, y) {
                    if px.a > 0 {
                        count += 1;
                    }
                }
            }
        }
        count
    }

    pub fn count_visible(&self) -> usize {
        self.pixels.chunks_exact(4).filter(|p| p[3] > 0).count()
    }

    /// Fill an axis-aligned rectangle `[x0..x1, y0..y1]`.
    pub fn fill_rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, color: Rgba) {
        if color.a == 0 {
            return;
        }
        let min_x = (x0.min(x1).floor() as i32).max(0);
        let max_x = (x0.max(x1).ceil() as i32).min(self.width as i32);
        let min_y = (y0.min(y1).floor() as i32).max(0);
        let max_y = (y0.max(y1).ceil() as i32).min(self.height as i32);
        for y in min_y..max_y {
            for x in min_x..max_x {
                self.blend_pixel(x, y, color);
            }
        }
    }

    /// Stroke an axis-aligned rectangle outline with thickness `width`.
    pub fn stroke_rect(&mut self, x0: f64, y0: f64, x1: f64, y1: f64, width: f64, color: Rgba) {
        if color.a == 0 || width <= 0.0 {
            return;
        }
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);
        let half = (width * 0.5).max(0.5);

        let outer_min_x = ((min_x - half).floor() as i32).max(0);
        let outer_max_x = ((max_x + half).ceil() as i32).min(self.width as i32);
        let outer_min_y = ((min_y - half).floor() as i32).max(0);
        let outer_max_y = ((max_y + half).ceil() as i32).min(self.height as i32);

        let inner_min_x = min_x + half;
        let inner_max_x = max_x - half;
        let inner_min_y = min_y + half;
        let inner_max_y = max_y - half;

        for y in outer_min_y..outer_max_y {
            let py = y as f64 + 0.5;
            for x in outer_min_x..outer_max_x {
                let px = x as f64 + 0.5;
                let inside_inner = px > inner_min_x
                    && px < inner_max_x
                    && py > inner_min_y
                    && py < inner_max_y;
                if inside_inner {
                    continue;
                }
                let dx = (px - px.clamp(min_x, max_x)).abs();
                let dy = (py - py.clamp(min_y, max_y)).abs();
                let edge_dist = if px >= min_x && px <= max_x && py >= min_y && py <= max_y {
                    (px - min_x)
                        .min(max_x - px)
                        .min(py - min_y)
                        .min(max_y - py)
                } else {
                    (dx * dx + dy * dy).sqrt()
                };
                let cov = (half + 0.5 - edge_dist).clamp(0.0, 1.0) as f32;
                self.blend_pixel_coverage(x, y, color, cov);
            }
        }
    }

    /// Stroke a dashed axis-aligned rectangle (used for ink selection boxes).
    pub fn stroke_dashed_rect(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        width: f64,
        dash: f64,
        color: Rgba,
    ) {
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);
        let step = dash.max(2.0);
        let draw_dashed = |canvas: &mut RgbaCanvas, ax: f64, ay: f64, bx: f64, by: f64| {
            let len = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt();
            if len < 0.5 {
                return;
            }
            let mut d = 0.0;
            while d < len {
                let d_end = (d + step).min(len);
                let t0 = d / len;
                let t1 = d_end / len;
                canvas.draw_line(
                    ax + (bx - ax) * t0,
                    ay + (by - ay) * t0,
                    ax + (bx - ax) * t1,
                    ay + (by - ay) * t1,
                    width,
                    color,
                );
                d += step * 2.0;
            }
        };
        draw_dashed(self, min_x, min_y, max_x, min_y);
        draw_dashed(self, max_x, min_y, max_x, max_y);
        draw_dashed(self, max_x, max_y, min_x, max_y);
        draw_dashed(self, min_x, max_y, min_x, min_y);
    }

    /// Draw an anti-aliased thick line segment with round caps.
    pub fn draw_line(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        width: f64,
        color: Rgba,
    ) {
        if color.a == 0 || width <= 0.0 {
            return;
        }
        let radius = (width * 0.5).max(0.5);
        let min_x = ((x0.min(x1) - radius - 1.0).floor() as i32).max(0);
        let max_x = ((x0.max(x1) + radius + 1.0).ceil() as i32).min(self.width as i32 - 1);
        let min_y = ((y0.min(y1) - radius - 1.0).floor() as i32).max(0);
        let max_y = ((y0.max(y1) + radius + 1.0).ceil() as i32).min(self.height as i32 - 1);
        for y in min_y..=max_y {
            let py = y as f64 + 0.5;
            for x in min_x..=max_x {
                let px = x as f64 + 0.5;
                let dist = point_to_segment_distance(px, py, x0, y0, x1, y1);
                let cov = (radius + 0.5 - dist).clamp(0.0, 1.0) as f32;
                self.blend_pixel_coverage(x, y, color, cov);
            }
        }
    }

    /// Draw a filled anti-aliased circle.
    pub fn draw_circle_fill(&mut self, cx: f64, cy: f64, radius: f64, color: Rgba) {
        if color.a == 0 || radius <= 0.0 {
            return;
        }
        let min_x = ((cx - radius - 1.0).floor() as i32).max(0);
        let max_x = ((cx + radius + 1.0).ceil() as i32).min(self.width as i32 - 1);
        let min_y = ((cy - radius - 1.0).floor() as i32).max(0);
        let max_y = ((cy + radius + 1.0).ceil() as i32).min(self.height as i32 - 1);
        for y in min_y..=max_y {
            let dy = y as f64 + 0.5 - cy;
            for x in min_x..=max_x {
                let dx = x as f64 + 0.5 - cx;
                let dist = (dx * dx + dy * dy).sqrt();
                let cov = (radius + 0.5 - dist).clamp(0.0, 1.0) as f32;
                self.blend_pixel_coverage(x, y, color, cov);
            }
        }
    }

    /// Draw a stroked anti-aliased circle outline.
    pub fn draw_circle_stroke(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        width: f64,
        color: Rgba,
    ) {
        if color.a == 0 || radius <= 0.0 || width <= 0.0 {
            return;
        }
        let half = (width * 0.5).max(0.5);
        let outer = radius + half + 1.0;
        let min_x = ((cx - outer).floor() as i32).max(0);
        let max_x = ((cx + outer).ceil() as i32).min(self.width as i32 - 1);
        let min_y = ((cy - outer).floor() as i32).max(0);
        let max_y = ((cy + outer).ceil() as i32).min(self.height as i32 - 1);
        for y in min_y..=max_y {
            let dy = y as f64 + 0.5 - cy;
            for x in min_x..=max_x {
                let dx = x as f64 + 0.5 - cx;
                let dist = ((dx * dx + dy * dy).sqrt() - radius).abs();
                let cov = (half + 0.5 - dist).clamp(0.0, 1.0) as f32;
                self.blend_pixel_coverage(x, y, color, cov);
            }
        }
    }

    /// Convenience helper drawing optional fill followed by optional stroke.
    pub fn draw_circle(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        width: f64,
        stroke: Option<Rgba>,
        fill: Option<Rgba>,
    ) {
        if let Some(f) = fill {
            self.draw_circle_fill(cx, cy, radius, f);
        }
        if let Some(s) = stroke {
            self.draw_circle_stroke(cx, cy, radius, width, s);
        }
    }

    /// Draw an anti-aliased circular arc from `start_degrees` to `end_degrees`.
    /// Angles follow standard screen coordinates (`0°` = +X right, `90°` = +Y down).
    pub fn draw_arc(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        start_degrees: f64,
        end_degrees: f64,
        width: f64,
        color: Rgba,
    ) {
        if color.a == 0 || radius <= 0.0 || width <= 0.0 {
            return;
        }
        let sweep = end_degrees - start_degrees;
        if sweep.abs() >= 360.0 {
            self.draw_circle_stroke(cx, cy, radius, width, color);
            return;
        }
        let (arc_start, arc_sweep) = if sweep >= 0.0 {
            (start_degrees.rem_euclid(360.0), sweep)
        } else {
            (end_degrees.rem_euclid(360.0), -sweep)
        };
        let start_rad = arc_start.to_radians();
        let end_rad = (arc_start + arc_sweep).to_radians();
        let sx = cx + radius * start_rad.cos();
        let sy = cy + radius * start_rad.sin();
        let ex = cx + radius * end_rad.cos();
        let ey = cy + radius * end_rad.sin();

        let half = (width * 0.5).max(0.5);
        let outer = radius + half + 1.0;
        let min_x = ((cx - outer).floor() as i32).max(0);
        let max_x = ((cx + outer).ceil() as i32).min(self.width as i32 - 1);
        let min_y = ((cy - outer).floor() as i32).max(0);
        let max_y = ((cy + outer).ceil() as i32).min(self.height as i32 - 1);

        for y in min_y..=max_y {
            let py = y as f64 + 0.5;
            let dy = py - cy;
            for x in min_x..=max_x {
                let px = x as f64 + 0.5;
                let dx = px - cx;
                let angle = dy.atan2(dx).to_degrees().rem_euclid(360.0);
                let delta = (angle - arc_start).rem_euclid(360.0);
                let dist = if delta <= arc_sweep {
                    ((dx * dx + dy * dy).sqrt() - radius).abs()
                } else {
                    let ds = ((px - sx).powi(2) + (py - sy).powi(2)).sqrt();
                    let de = ((px - ex).powi(2) + (py - ey).powi(2)).sqrt();
                    ds.min(de)
                };
                let cov = (half + 0.5 - dist).clamp(0.0, 1.0) as f32;
                self.blend_pixel_coverage(x, y, color, cov);
            }
        }
    }

    /// Draw a connected polyline with anti-aliased joints (no double-blending on small translucent polylines).
    pub fn draw_polyline(&mut self, points: &[[f64; 2]], width: f64, color: Rgba) {
        if points.is_empty() || color.a == 0 || width <= 0.0 {
            return;
        }
        if points.len() == 1 {
            self.draw_circle_fill(points[0][0], points[0][1], (width * 0.5).max(0.5), color);
            return;
        }
        let radius = (width * 0.5).max(0.5);
        if color.a < 255 {
            let mut min_fx = f64::INFINITY;
            let mut max_fx = f64::NEG_INFINITY;
            let mut min_fy = f64::INFINITY;
            let mut max_fy = f64::NEG_INFINITY;
            for p in points {
                min_fx = min_fx.min(p[0]);
                max_fx = max_fx.max(p[0]);
                min_fy = min_fy.min(p[1]);
                max_fy = max_fy.max(p[1]);
            }
            let min_x = ((min_fx - radius - 1.0).floor() as i32).max(0);
            let max_x = ((max_fx + radius + 1.0).ceil() as i32).min(self.width as i32 - 1);
            let min_y = ((min_fy - radius - 1.0).floor() as i32).max(0);
            let max_y = ((max_fy + radius + 1.0).ceil() as i32).min(self.height as i32 - 1);
            let bw = (max_x - min_x + 1).max(0) as usize;
            let bh = (max_y - min_y + 1).max(0) as usize;
            if bw > 0 && bh > 0 && bw.saturating_mul(bh) <= 256 * 256 {
                let mut mask = vec![0.0f32; bw * bh];
                for seg in points.windows(2) {
                    let [x0, y0] = seg[0];
                    let [x1, y1] = seg[1];
                    let sx0 = ((x0.min(x1) - radius - 1.0).floor() as i32).max(min_x);
                    let sx1 = ((x0.max(x1) + radius + 1.0).ceil() as i32).min(max_x);
                    let sy0 = ((y0.min(y1) - radius - 1.0).floor() as i32).max(min_y);
                    let sy1 = ((y0.max(y1) + radius + 1.0).ceil() as i32).min(max_y);
                    for y in sy0..=sy1 {
                        let py = y as f64 + 0.5;
                        for x in sx0..=sx1 {
                            let px = x as f64 + 0.5;
                            let dist = point_to_segment_distance(px, py, x0, y0, x1, y1);
                            let cov = (radius + 0.5 - dist).clamp(0.0, 1.0) as f32;
                            let mi = (y - min_y) as usize * bw + (x - min_x) as usize;
                            if cov > mask[mi] {
                                mask[mi] = cov;
                            }
                        }
                    }
                }
                for by in 0..bh {
                    for bx in 0..bw {
                        let cov = mask[by * bw + bx];
                        if cov > 0.0 {
                            self.blend_pixel_coverage(
                                min_x + bx as i32,
                                min_y + by as i32,
                                color,
                                cov,
                            );
                        }
                    }
                }
                return;
            }
        }
        for seg in points.windows(2) {
            self.draw_line(seg[0][0], seg[0][1], seg[1][0], seg[1][1], width, color);
        }
    }

    /// Fill an anti-aliased rounded rectangle.
    pub fn fill_rounded_rect(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        radius: f64,
        color: Rgba,
    ) {
        if color.a == 0 {
            return;
        }
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);
        let hw = (max_x - min_x) * 0.5;
        let hh = (max_y - min_y) * 0.5;
        if hw <= 0.0 || hh <= 0.0 {
            return;
        }
        let r = radius.clamp(0.0, hw.min(hh));
        let cx = min_x + hw;
        let cy = min_y + hh;
        let px0 = ((min_x - 1.0).floor() as i32).max(0);
        let px1 = ((max_x + 1.0).ceil() as i32).min(self.width as i32 - 1);
        let py0 = ((min_y - 1.0).floor() as i32).max(0);
        let py1 = ((max_y + 1.0).ceil() as i32).min(self.height as i32 - 1);
        for y in py0..=py1 {
            let py = y as f64 + 0.5;
            for x in px0..=px1 {
                let px = x as f64 + 0.5;
                let sd = rounded_box_sdf(px - cx, py - cy, hw, hh, r);
                let cov = (0.5 - sd).clamp(0.0, 1.0) as f32;
                self.blend_pixel_coverage(x, y, color, cov);
            }
        }
    }

    /// Stroke an anti-aliased rounded rectangle outline.
    pub fn stroke_rounded_rect(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        radius: f64,
        width: f64,
        color: Rgba,
    ) {
        if color.a == 0 || width <= 0.0 {
            return;
        }
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);
        let hw = (max_x - min_x) * 0.5;
        let hh = (max_y - min_y) * 0.5;
        if hw <= 0.0 || hh <= 0.0 {
            return;
        }
        let r = radius.clamp(0.0, hw.min(hh));
        let half = (width * 0.5).max(0.5);
        let cx = min_x + hw;
        let cy = min_y + hh;
        let px0 = ((min_x - half - 1.0).floor() as i32).max(0);
        let px1 = ((max_x + half + 1.0).ceil() as i32).min(self.width as i32 - 1);
        let py0 = ((min_y - half - 1.0).floor() as i32).max(0);
        let py1 = ((max_y + half + 1.0).ceil() as i32).min(self.height as i32 - 1);
        for y in py0..=py1 {
            let py = y as f64 + 0.5;
            for x in px0..=px1 {
                let px = x as f64 + 0.5;
                let sd = rounded_box_sdf(px - cx, py - cy, hw, hh, r).abs();
                let cov = (half + 0.5 - sd).clamp(0.0, 1.0) as f32;
                self.blend_pixel_coverage(x, y, color, cov);
            }
        }
    }

    /// Draw a frosted glass rounded platter card with subtle drop shadow, translucent fill, sheen, and border.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_rounded_platter(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        radius: f64,
        fill: Rgba,
        border: Rgba,
        border_width: f64,
    ) {
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);
        let hw = (max_x - min_x) * 0.5;
        let hh = (max_y - min_y) * 0.5;
        if hw <= 0.0 || hh <= 0.0 {
            return;
        }
        let r = radius.clamp(0.0, hw.min(hh));

        // Soft layered drop shadow underneath.
        let shadow_spread = 6.0;
        let cx = min_x + hw;
        let cy = min_y + hh + 3.0;
        let sx0 = ((min_x - shadow_spread).floor() as i32).max(0);
        let sx1 = ((max_x + shadow_spread).ceil() as i32).min(self.width as i32 - 1);
        let sy0 = ((min_y + 3.0 - shadow_spread).floor() as i32).max(0);
        let sy1 = ((max_y + 3.0 + shadow_spread).ceil() as i32).min(self.height as i32 - 1);
        for y in sy0..=sy1 {
            let py = y as f64 + 0.5;
            for x in sx0..=sx1 {
                let px = x as f64 + 0.5;
                let sd = rounded_box_sdf(px - cx, py - cy, hw, hh, r);
                if sd >= 0.0 && sd < shadow_spread {
                    let t = 1.0 - sd / shadow_spread;
                    let alpha = (t * t * 72.0).round() as u8;
                    if alpha > 0 {
                        self.blend_pixel(x, y, Rgba::new(0, 0, 0, alpha));
                    }
                }
            }
        }

        // Translucent frosted glass body.
        self.fill_rounded_rect(min_x, min_y, max_x, max_y, r, fill);

        // Subtle top sheen band for frosted-glass highlight.
        let sheen_h = ((max_y - min_y) * 0.28).clamp(2.0, 18.0);
        let sheen_color = Rgba::new(255, 255, 255, 22);
        self.fill_rounded_rect(
            min_x + 1.0,
            min_y + 1.0,
            max_x - 1.0,
            (min_y + sheen_h).min(max_y - 1.0),
            (r - 1.0).max(0.0),
            sheen_color,
        );

        // Crisp rounded border.
        if border.a > 0 && border_width > 0.0 {
            self.stroke_rounded_rect(min_x, min_y, max_x, max_y, r, border_width, border);
        }
    }

    /// Measure the pill dimensions `(width, height)` for a bitmap label.
    pub fn measure_bitmap_label(text: &str, scale: u32) -> (f64, f64) {
        let s = scale.max(1) as f64;
        let pad_x = 6.0 * s;
        let pad_y = 4.0 * s;
        let lines: Vec<&str> = if text.is_empty() {
            vec![""]
        } else {
            text.split('\n').collect()
        };
        let max_cols = lines
            .iter()
            .map(|l| l.chars().count())
            .max()
            .unwrap_or(0);
        let glyph_w = 5.0 * s;
        let advance_x = 6.0 * s;
        let text_w = if max_cols == 0 {
            0.0
        } else {
            (max_cols - 1) as f64 * advance_x + glyph_w
        };
        let glyph_h = 7.0 * s;
        let line_step = 9.0 * s;
        let text_h = (lines.len() - 1) as f64 * line_step + glyph_h;
        (text_w + pad_x * 2.0, text_h + pad_y * 2.0)
    }

    /// Render text using the built-in crisp 5x7 ASCII bitmap font with optional rounded pill background.
    /// Returns the rendered pill `(width, height)`.
    pub fn draw_bitmap_label(
        &mut self,
        x: f64,
        y: f64,
        text: &str,
        fg: Rgba,
        bg: Rgba,
        scale: u32,
    ) -> (f64, f64) {
        let s = scale.max(1);
        let sf = s as f64;
        let pad_x = 6.0 * sf;
        let pad_y = 4.0 * sf;
        let (pill_w, pill_h) = Self::measure_bitmap_label(text, s);

        if bg.a > 0 {
            let r = (5.0 * sf).min(pill_h * 0.5);
            self.fill_rounded_rect(x, y, x + pill_w, y + pill_h, r, bg);
            let border = Rgba::new(255, 255, 255, (bg.a as f32 * 0.28).round() as u8);
            self.stroke_rounded_rect(x, y, x + pill_w, y + pill_h, r, 1.0, border);
        }

        let lines: Vec<&str> = if text.is_empty() {
            vec![""]
        } else {
            text.split('\n').collect()
        };
        let start_x = (x + pad_x).round() as i32;
        let start_y = (y + pad_y).round() as i32;
        for (line_idx, line) in lines.iter().enumerate() {
            let ly = start_y + (line_idx as i32) * 9 * (s as i32);
            for (char_idx, ch) in line.chars().enumerate() {
                let lx = start_x + (char_idx as i32) * 6 * (s as i32);
                let glyph = glyph_5x7(ch);
                for (row, &bits) in glyph.iter().enumerate() {
                    for col in 0..5 {
                        if (bits & (1 << (4 - col))) != 0 {
                            for sy in 0..s as i32 {
                                for sx in 0..s as i32 {
                                    self.blend_pixel(
                                        lx + col * s as i32 + sx,
                                        ly + row as i32 * s as i32 + sy,
                                        fg,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        (pill_w, pill_h)
    }

    /// Draw the visual AI cursor with fading trail dots, state-tinted halo ring, and crisp rotated arrow.
    pub fn draw_visual_cursor(
        &mut self,
        x: f64,
        y: f64,
        angle_degrees: f64,
        state: CursorState,
        trail: &[[f64; 2]],
    ) {
        let accent = state.accent_color();

        // Trail dots oldest -> newest.
        let n = trail.len();
        for (i, p) in trail.iter().enumerate() {
            let t = (i + 1) as f32 / (n as f32 + 1.0);
            let r = 1.5 + 3.0 * t as f64;
            let dot_color = accent.scale_alpha(0.15 + 0.45 * t);
            self.draw_circle_fill(p[0], p[1], r, dot_color);
        }

        // Translucent outer halo ring tinted by state.
        self.draw_circle_fill(x, y, 16.0, accent.scale_alpha(0.16));
        self.draw_circle_stroke(x, y, 16.0, 2.0, accent.scale_alpha(0.88));

        // Rotated arrow pointer anchored with tip at (x, y).
        let rad = angle_degrees.to_radians();
        let (sin_a, cos_a) = rad.sin_cos();
        let rot = |lx: f64, ly: f64| -> [f64; 2] {
            [x + lx * cos_a - ly * sin_a, y + lx * sin_a + ly * cos_a]
        };

        let arrow = [
            rot(0.0, 0.0),
            rot(0.0, 20.0),
            rot(5.5, 14.5),
            rot(13.5, 13.0),
        ];

        // Fill polygon via bounding-box point-in-polygon with high-contrast white outline.
        let mut min_fx = f64::INFINITY;
        let mut max_fx = f64::NEG_INFINITY;
        let mut min_fy = f64::INFINITY;
        let mut max_fy = f64::NEG_INFINITY;
        for p in &arrow {
            min_fx = min_fx.min(p[0]);
            max_fx = max_fx.max(p[0]);
            min_fy = min_fy.min(p[1]);
            max_fy = max_fy.max(p[1]);
        }
        let px0 = ((min_fx - 1.0).floor() as i32).max(0);
        let px1 = ((max_fx + 1.0).ceil() as i32).min(self.width as i32 - 1);
        let py0 = ((min_fy - 1.0).floor() as i32).max(0);
        let py1 = ((max_fy + 1.0).ceil() as i32).min(self.height as i32 - 1);
        for py in py0..=py1 {
            for px in px0..=px1 {
                if point_in_polygon(px as f64 + 0.5, py as f64 + 0.5, &arrow) {
                    self.blend_pixel(px, py, accent);
                }
            }
        }
        let mut outline = arrow.to_vec();
        outline.push(arrow[0]);
        self.draw_polyline(&outline, 1.8, Rgba::WHITE);
    }

    /// Draw a confirmation countdown pill anchored near `(anchor_x, anchor_y)`.
    pub fn draw_confirm_pill(
        &mut self,
        anchor_x: f64,
        anchor_y: f64,
        title: &str,
        detail: Option<&str>,
        progress: f64,
    ) {
        let clamped_progress = progress.clamp(0.0, 1.0);
        let label_text = match detail {
            Some(d) if !d.is_empty() => format!("{title}\n{d}"),
            _ => title.to_string(),
        };
        let (text_w, text_h) = Self::measure_bitmap_label(&label_text, 1);
        let pill_w = text_w.max(120.0) + 16.0;
        let bar_h = 6.0;
        let pill_h = text_h + bar_h + 18.0;

        let mut x0 = anchor_x + 12.0;
        let mut y0 = anchor_y - pill_h - 10.0;
        if x0 + pill_w > self.width as f64 - 4.0 {
            x0 = (anchor_x - pill_w - 12.0).max(4.0);
        }
        if y0 < 4.0 {
            y0 = (anchor_y + 14.0).min((self.height as f64 - pill_h - 4.0).max(4.0));
        }

        // Anchor dot and connector stem.
        self.draw_circle_fill(anchor_x, anchor_y, 4.5, Rgba::ORANGE);
        self.draw_circle_stroke(anchor_x, anchor_y, 4.5, 1.5, Rgba::WHITE);
        self.draw_line(
            anchor_x,
            anchor_y,
            (x0 + 12.0).min(x0 + pill_w - 12.0),
            y0 + pill_h * 0.5,
            1.5,
            Rgba::ORANGE.scale_alpha(0.8),
        );

        // Glass card backdrop.
        self.draw_rounded_platter(
            x0,
            y0,
            x0 + pill_w,
            y0 + pill_h,
            10.0,
            Rgba::new(20, 24, 34, 232),
            Rgba::ORANGE.scale_alpha(0.9),
            1.8,
        );

        // Title and optional detail.
        self.draw_bitmap_label(
            x0 + 8.0,
            y0 + 4.0,
            &label_text,
            Rgba::new(248, 250, 252, 255),
            Rgba::TRANSPARENT,
            1,
        );

        // Countdown progress bar track & fill.
        let bx0 = x0 + 10.0;
        let bx1 = x0 + pill_w - 10.0;
        let by0 = y0 + pill_h - bar_h - 8.0;
        let by1 = by0 + bar_h;
        self.fill_rounded_rect(bx0, by0, bx1, by1, bar_h * 0.5, Rgba::new(255, 255, 255, 45));
        let fill_w = (bx1 - bx0) * clamped_progress;
        if fill_w >= 1.0 {
            self.fill_rounded_rect(
                bx0,
                by0,
                bx0 + fill_w,
                by1,
                bar_h * 0.5,
                Rgba::ORANGE,
            );
        }
    }
}

#[inline]
pub(crate) fn point_to_segment_distance(
    px: f64,
    py: f64,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> f64 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-12 {
        return ((px - x0).powi(2) + (py - y0).powi(2)).sqrt();
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = x0 + t * dx;
    let proj_y = y0 + t * dy;
    ((px - proj_x).powi(2) + (py - proj_y).powi(2)).sqrt()
}

#[inline]
fn rounded_box_sdf(px: f64, py: f64, hw: f64, hh: f64, r: f64) -> f64 {
    let qx = px.abs() - (hw - r);
    let qy = py.abs() - (hh - r);
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

fn point_in_polygon(px: f64, py: f64, poly: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        let intersects = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Compact 5x7 crisp bitmap font covering printable ASCII `0x20..=0x7E` plus fallback glyph.
pub(crate) fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '"' => [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '\'' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' | '–' | '—' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '@' => [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0F],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        '\\' => [0x00, 0x10, 0x08, 0x04, 0x02, 0x01, 0x00],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '`' => [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0D, 0x13, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0D, 0x13, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        '{' => [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '}' => [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        '°' => [0x06, 0x09, 0x09, 0x06, 0x00, 0x00, 0x00],
        '•' => [0x00, 0x00, 0x0E, 0x0E, 0x0E, 0x00, 0x00],
        _ => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1F], // hollow box fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_paint_expected_regions() {
        let mut c = RgbaCanvas::new(240, 180);

        c.draw_line(10.0, 10.0, 70.0, 40.0, 4.0, Rgba::RED);
        assert!(c.count_visible_in_rect(8, 8, 72, 42) > 50);
        assert_eq!(c.count_visible_in_rect(200, 150, 240, 180), 0);

        c.draw_circle_stroke(120.0, 50.0, 20.0, 3.0, Rgba::BLUE);
        assert!(c.count_visible_in_rect(98, 28, 142, 72) > 80);
        // Center of stroked circle stays transparent.
        assert_eq!(c.get_pixel(120, 50).unwrap().a, 0);

        c.draw_arc(190.0, 50.0, 20.0, 0.0, 180.0, 3.0, Rgba::GREEN);
        // Bottom half (+Y) painted, top half (-Y) empty.
        assert!(c.count_visible_in_rect(170, 55, 210, 75) > 20);
        assert_eq!(c.count_visible_in_rect(180, 25, 200, 38), 0);

        c.draw_polyline(&[[10.0, 80.0], [50.0, 100.0], [90.0, 80.0]], 3.0, Rgba::PURPLE);
        assert!(c.count_visible_in_rect(10, 78, 92, 104) > 50);

        c.draw_rounded_platter(
            110.0,
            85.0,
            210.0,
            135.0,
            10.0,
            Rgba::new(20, 24, 34, 180),
            Rgba::WHITE,
            1.5,
        );
        assert!(c.count_visible_in_rect(115, 90, 205, 130) > 1000);

        let (lw, lh) = c.draw_bitmap_label(
            10.0,
            120.0,
            "Hi!",
            Rgba::WHITE,
            Rgba::new(0, 0, 0, 200),
            1,
        );
        assert!(lw > 20.0 && lh > 10.0);
        assert!(c.count_visible_in_rect(10, 120, 45, 140) > 100);
    }

    #[test]
    fn cursor_and_confirm_pill_render_non_zero_pixels() {
        let mut c = RgbaCanvas::new(320, 200);
        c.draw_visual_cursor(
            100.0,
            90.0,
            15.0,
            CursorState::Working,
            &[[70.0, 80.0], [82.0, 84.0], [92.0, 87.0]],
        );
        assert!(c.count_visible_in_rect(65, 75, 125, 120) > 120);

        c.draw_confirm_pill(220.0, 130.0, "Click Save?", Some("Press Esc"), 0.65);
        assert!(c.count_visible_in_rect(60, 40, 250, 160) > 1000);
    }
}
