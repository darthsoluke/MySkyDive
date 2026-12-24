use crate::color::Rgba;
use crate::ink::{InkAction, InkEngine};
use crate::raster::{CursorState, RgbaCanvas};
use crate::OverlayError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use skydive_protocol::{
    CommandOp, CommandUpdate, DrawingStyle, Point2D, SkydiveCommand, MAX_CANVAS_WINDOWS,
};
use std::collections::{HashMap, VecDeque};

/// Default root canvas identifier.
pub const DEFAULT_CANVAS_ID: &str = "default";

const DEFAULT_LABEL_BG: Rgba = Rgba::new(15, 23, 42, 220);
const DEFAULT_LABEL_FG: Rgba = Rgba::new(248, 250, 252, 255);
const DEFAULT_PLATTER_FILL: Rgba = Rgba::new(24, 28, 38, 195);
const DEFAULT_PLATTER_BORDER: Rgba = Rgba::new(255, 255, 255, 95);
const DEFAULT_TRAIL_LEN: usize = 12;

/// Metadata snapshot returned by `computer.canvas.list`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasInfo {
    pub canvas_id: String,
    pub origin: Point2D,
    pub size: Point2D,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    pub visible: bool,
    pub annotation_count: usize,
}

/// Active confirmation countdown pill anchored at a screen coordinate.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfirmPill {
    pub at: Point2D,
    pub title: String,
    pub text: Option<String>,
    pub action: Option<String>,
    pub duration_ms: f64,
    pub remaining_ms: f64,
}

impl ConfirmPill {
    pub fn progress(&self) -> f64 {
        if self.duration_ms <= 0.0 || !self.duration_ms.is_finite() {
            return 0.0;
        }
        (self.remaining_ms / self.duration_ms).clamp(0.0, 1.0)
    }
}

/// Tracked visual cursor state including trail ring buffer.
#[derive(Debug, Clone)]
pub struct CursorVisual {
    pub position: Point2D,
    pub angle_degrees: f64,
    pub state: CursorState,
    pub visible: bool,
    trail: VecDeque<Point2D>,
    max_trail_len: usize,
}

impl CursorVisual {
    pub fn new(x: f64, y: f64) -> Self {
        Self {
            position: [x, y],
            angle_degrees: 0.0,
            state: CursorState::Idle,
            visible: true,
            trail: VecDeque::with_capacity(DEFAULT_TRAIL_LEN),
            max_trail_len: DEFAULT_TRAIL_LEN,
        }
    }

    pub fn move_to(&mut self, x: f64, y: f64) {
        if self.max_trail_len > 0 {
            if self.trail.len() == self.max_trail_len {
                self.trail.pop_front();
            }
            self.trail.push_back(self.position);
        }
        self.position = [x, y];
    }

    pub fn trail(&self) -> Vec<Point2D> {
        self.trail.iter().copied().collect()
    }

    pub fn clear_trail(&mut self) {
        self.trail.clear();
    }
}

#[derive(Debug, Clone)]
struct Annotation {
    drawing_id: Option<String>,
    command: SkydiveCommand,
}

#[derive(Debug, Clone)]
struct CanvasWindow {
    id: String,
    origin: Point2D,
    size: Point2D,
    title: Option<String>,
    visible: bool,
    annotations: Vec<Annotation>,
    ink: InkEngine,
}

impl CanvasWindow {
    fn new(id: String, origin: Point2D, size: Point2D, title: Option<String>) -> Self {
        let w = size[0].round().max(1.0) as u32;
        let h = size[1].round().max(1.0) as u32;
        Self {
            id,
            origin,
            size: [w as f64, h as f64],
            title,
            visible: true,
            annotations: Vec::new(),
            ink: InkEngine::new(w, h),
        }
    }

    fn info(&self) -> CanvasInfo {
        CanvasInfo {
            canvas_id: self.id.clone(),
            origin: self.origin,
            size: self.size,
            title: self.title.clone(),
            visible: self.visible,
            annotation_count: self.annotations.len(),
        }
    }

    fn clear_all(&mut self) {
        self.annotations.clear();
        self.ink.clear();
    }
}

#[derive(Debug, Clone)]
enum PreviewKind {
    Annotation,
    Ink,
}

#[derive(Debug, Clone)]
struct PreviewEntry {
    canvas_id: String,
    kind: PreviewKind,
    command: SkydiveCommand,
}

/// Complete dual-layer overlay scene holding up to `MAX_CANVAS_WINDOWS` (32) floating canvases,
/// streaming command previews, visual cursor, confirmation pill, and user-customizable label theme.
#[derive(Debug, Clone)]
pub struct OverlayScene {
    width: u32,
    height: u32,
    canvas_order: Vec<String>,
    canvases: HashMap<String, CanvasWindow>,
    preview_order: Vec<String>,
    previews: HashMap<String, PreviewEntry>,
    cursor: CursorVisual,
    confirm_pill: Option<ConfirmPill>,
    label_bg: Rgba,
    label_fg: Rgba,
}

impl OverlayScene {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let mut canvases = HashMap::new();
        canvases.insert(
            DEFAULT_CANVAS_ID.to_string(),
            CanvasWindow::new(
                DEFAULT_CANVAS_ID.to_string(),
                [0.0, 0.0],
                [w as f64, h as f64],
                None,
            ),
        );
        Self {
            width: w,
            height: h,
            canvas_order: vec![DEFAULT_CANVAS_ID.to_string()],
            canvases,
            preview_order: Vec::new(),
            previews: HashMap::new(),
            cursor: CursorVisual::new(w as f64 * 0.5, h as f64 * 0.5),
            confirm_pill: None,
            label_bg: DEFAULT_LABEL_BG,
            label_fg: DEFAULT_LABEL_FG,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn canvas_count(&self) -> usize {
        self.canvases.len()
    }

    pub fn list_canvases(&self) -> Vec<CanvasInfo> {
        self.canvas_order
            .iter()
            .filter_map(|id| self.canvases.get(id).map(CanvasWindow::info))
            .collect()
    }

    pub fn active_preview_count(&self) -> usize {
        self.previews.len()
    }

    pub fn cursor(&self) -> &CursorVisual {
        &self.cursor
    }

    pub fn set_cursor_position(&mut self, x: f64, y: f64) {
        self.cursor.move_to(x, y);
    }

    pub fn set_cursor_state(&mut self, state: CursorState) {
        self.cursor.state = state;
    }

    pub fn set_cursor_angle(&mut self, degrees: f64) {
        self.cursor.angle_degrees = degrees;
    }

    pub fn set_cursor_visible(&mut self, visible: bool) {
        self.cursor.visible = visible;
    }

    pub fn confirm_pill(&self) -> Option<&ConfirmPill> {
        self.confirm_pill.as_ref()
    }

    pub fn set_confirm_pill(&mut self, pill: Option<ConfirmPill>) {
        self.confirm_pill = pill;
    }

    pub fn update_confirm_remaining(&mut self, remaining_ms: f64) {
        if let Some(pill) = &mut self.confirm_pill {
            pill.remaining_ms = remaining_ms.max(0.0);
        }
    }

    /// Customize default on-screen caption label background and foreground colors.
    pub fn set_label_theme(
        &mut self,
        bg: Option<&str>,
        fg: Option<&str>,
    ) -> Result<(), OverlayError> {
        let parsed_bg = bg.map(Rgba::parse).transpose()?;
        let parsed_fg = fg.map(Rgba::parse).transpose()?;
        if let Some(c) = parsed_bg {
            self.label_bg = c;
        }
        if let Some(c) = parsed_fg {
            self.label_fg = c;
        }
        Ok(())
    }

    pub fn label_theme(&self) -> (Rgba, Rgba) {
        (self.label_bg, self.label_fg)
    }

    /// Apply a complete `SkydiveCommand`. Returns canvas list JSON for `CanvasList`.
    pub fn apply_command(&mut self, cmd: &SkydiveCommand) -> Result<Option<Value>, OverlayError> {
        match cmd {
            SkydiveCommand::Move { x, y, .. } => {
                let nx = x.resolve(self.cursor.position[0]);
                let ny = y.resolve(self.cursor.position[1]);
                self.cursor.move_to(nx, ny);
                Ok(None)
            }
            SkydiveCommand::Angle { degrees } => {
                self.cursor.angle_degrees = *degrees;
                Ok(None)
            }
            SkydiveCommand::Confirm {
                ms,
                at,
                action,
                title,
                text,
            } => {
                let dur = ms.max(0.0);
                self.confirm_pill = Some(ConfirmPill {
                    at: *at,
                    title: title
                        .clone()
                        .or_else(|| action.clone())
                        .unwrap_or_else(|| "Confirm".to_string()),
                    text: text.clone(),
                    action: action.clone(),
                    duration_ms: dur,
                    remaining_ms: dur,
                });
                Ok(None)
            }
            SkydiveCommand::CancelConfirmation {} => {
                self.confirm_pill = None;
                Ok(None)
            }
            SkydiveCommand::Canvas {
                action,
                canvas_id,
                origin,
                size,
                title,
            } => {
                self.apply_canvas_action(action, canvas_id, *origin, *size, title.clone())?;
                Ok(None)
            }
            SkydiveCommand::CanvasList {} => {
                let list = self.list_canvases();
                Ok(Some(json!({ "canvases": list })))
            }
            SkydiveCommand::ClearAnnotations {
                drawing_id,
                canvas_id,
            } => {
                self.apply_clear_annotations(drawing_id.as_deref(), canvas_id.as_deref())?;
                Ok(None)
            }
            SkydiveCommand::Box {
                drawing_id,
                canvas_id,
                ..
            }
            | SkydiveCommand::Fill {
                drawing_id,
                canvas_id,
                ..
            }
            | SkydiveCommand::Rect {
                drawing_id,
                canvas_id,
                ..
            }
            | SkydiveCommand::Line {
                drawing_id,
                canvas_id,
                ..
            }
            | SkydiveCommand::Circle {
                drawing_id,
                canvas_id,
                ..
            }
            | SkydiveCommand::Arc {
                drawing_id,
                canvas_id,
                ..
            }
            | SkydiveCommand::Polyline {
                drawing_id,
                canvas_id,
                ..
            }
            | SkydiveCommand::Label {
                drawing_id,
                canvas_id,
                ..
            }
            | SkydiveCommand::Platter {
                drawing_id,
                canvas_id,
                ..
            } => {
                let target_id = canvas_id.as_deref().unwrap_or(DEFAULT_CANVAS_ID);
                let canvas = self
                    .canvases
                    .get_mut(target_id)
                    .ok_or_else(|| OverlayError::CanvasNotFound(target_id.to_string()))?;
                if let Some(did) = drawing_id {
                    canvas
                        .annotations
                        .retain(|a| a.drawing_id.as_deref() != Some(did.as_str()));
                }
                canvas.annotations.push(Annotation {
                    drawing_id: drawing_id.clone(),
                    command: cmd.clone(),
                });
                Ok(None)
            }
            SkydiveCommand::Ink {
                tool,
                gesture,
                color,
                size,
                speed,
                points,
                text,
                canvas_id,
            } => {
                let target_id = canvas_id.as_deref().unwrap_or(DEFAULT_CANVAS_ID);
                let canvas = self
                    .canvases
                    .get_mut(target_id)
                    .ok_or_else(|| OverlayError::CanvasNotFound(target_id.to_string()))?;
                canvas.ink.apply_action(InkAction {
                    tool: *tool,
                    gesture: *gesture,
                    color: color.as_deref(),
                    size: *size,
                    speed: *speed,
                    points: points.as_deref(),
                    text: text.as_deref(),
                })?;
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    /// Apply a streaming `CommandUpdate` (`begin -> delta -> ready / cancelled`).
    pub fn apply_update(&mut self, update: &CommandUpdate) -> Result<Option<Value>, OverlayError> {
        match update.op {
            CommandOp::Begin => {
                let mut cmd = if let Some(c) = &update.command {
                    c.clone()
                } else if let Some(built) = self.build_preview_command(update) {
                    built
                } else {
                    return Ok(None);
                };

                if let Some(chunk) = &update.append {
                    append_text_to_command(&mut cmd, update.field.as_deref(), chunk);
                }

                let (canvas_id, kind) = classify_preview(&cmd);
                if !self.canvases.contains_key(&canvas_id) {
                    return Err(OverlayError::CanvasNotFound(canvas_id));
                }

                self.remove_preview(&update.command_id);
                self.preview_order.push(update.command_id.clone());
                self.previews.insert(
                    update.command_id.clone(),
                    PreviewEntry {
                        canvas_id,
                        kind,
                        command: cmd,
                    },
                );
                Ok(None)
            }
            CommandOp::Delta => {
                let Some(entry) = self.previews.get_mut(&update.command_id) else {
                    return Ok(None);
                };
                if let Some(cmd) = &update.command {
                    let (canvas_id, kind) = classify_preview(cmd);
                    entry.canvas_id = canvas_id;
                    entry.kind = kind;
                    entry.command = cmd.clone();
                }
                if let Some(preview_val) = &update.preview {
                    merge_preview_value(&mut entry.command, preview_val);
                }
                if let Some(chunk) = &update.append {
                    append_text_to_command(&mut entry.command, update.field.as_deref(), chunk);
                }
                Ok(None)
            }
            CommandOp::Ready => {
                let pending = self.remove_preview(&update.command_id);
                if let Some(cmd) = &update.command {
                    self.apply_command(cmd)
                } else if let Some(mut entry) = pending {
                    if let Some(preview_val) = &update.preview {
                        merge_preview_value(&mut entry.command, preview_val);
                    }
                    if let Some(chunk) = &update.append {
                        append_text_to_command(&mut entry.command, update.field.as_deref(), chunk);
                    }
                    self.apply_command(&entry.command)
                } else {
                    Ok(None)
                }
            }
            CommandOp::Cancelled => {
                self.remove_preview(&update.command_id);
                Ok(None)
            }
        }
    }

    /// Render the complete composited RGBA framebuffer across all visible canvases,
    /// active streaming previews, visual cursor, and confirmation pill.
    pub fn render_composite(&self) -> RgbaCanvas {
        let mut frame = RgbaCanvas::new(self.width, self.height);

        for id in &self.canvas_order {
            let Some(window) = self.canvases.get(id) else {
                continue;
            };
            if !window.visible {
                continue;
            }
            let w = window.size[0].round().max(1.0) as u32;
            let h = window.size[1].round().max(1.0) as u32;
            let mut local = RgbaCanvas::new(w, h);

            // Subtle floating window chrome for titled non-default canvases.
            if window.id != DEFAULT_CANVAS_ID {
                if let Some(title) = &window.title {
                    local.draw_rounded_platter(
                        0.0,
                        0.0,
                        w as f64,
                        h as f64,
                        10.0,
                        Rgba::new(15, 23, 42, 32),
                        Rgba::new(255, 255, 255, 64),
                        1.0,
                    );
                    local.draw_bitmap_label(
                        6.0,
                        6.0,
                        title,
                        self.label_fg,
                        self.label_bg,
                        1,
                    );
                }
            }

            // Ink layer: clone only if this canvas has active streaming ink previews.
            let ink_previews: Vec<&SkydiveCommand> = self
                .preview_order
                .iter()
                .filter_map(|pid| self.previews.get(pid))
                .filter(|p| p.canvas_id == *id && matches!(p.kind, PreviewKind::Ink))
                .map(|p| &p.command)
                .collect();

            if ink_previews.is_empty() {
                window.ink.composite_into(&mut local, 0, 0);
            } else {
                let mut temp_ink = window.ink.clone();
                for cmd in ink_previews {
                    if let SkydiveCommand::Ink {
                        tool,
                        gesture,
                        color,
                        size,
                        speed,
                        points,
                        text,
                        ..
                    } = cmd
                    {
                        let _ = temp_ink.apply_action(InkAction {
                            tool: *tool,
                            gesture: *gesture,
                            color: color.as_deref(),
                            size: *size,
                            speed: *speed,
                            points: points.as_deref(),
                            text: text.as_deref(),
                        });
                    }
                }
                temp_ink.composite_into(&mut local, 0, 0);
            }

            // Committed vector/glass/label annotations.
            for ann in &window.annotations {
                self.render_annotation(&mut local, &ann.command);
            }

            // Active streaming vector/label previews.
            for pid in &self.preview_order {
                if let Some(entry) = self.previews.get(pid) {
                    if entry.canvas_id == *id && matches!(entry.kind, PreviewKind::Annotation) {
                        self.render_annotation(&mut local, &entry.command);
                    }
                }
            }

            frame.blit_over(
                &local,
                window.origin[0].round() as i32,
                window.origin[1].round() as i32,
            );
        }

        // Visual cursor overlay.
        if self.cursor.visible {
            let trail = self.cursor.trail();
            frame.draw_visual_cursor(
                self.cursor.position[0],
                self.cursor.position[1],
                self.cursor.angle_degrees,
                self.cursor.state,
                &trail,
            );
        }

        // Confirmation pill overlay.
        if let Some(pill) = &self.confirm_pill {
            frame.draw_confirm_pill(
                pill.at[0],
                pill.at[1],
                &pill.title,
                pill.text.as_deref(),
                pill.progress(),
            );
        }

        frame
    }

    fn apply_canvas_action(
        &mut self,
        action: &str,
        canvas_id: &str,
        origin: Option<Point2D>,
        size: Option<Point2D>,
        title: Option<String>,
    ) -> Result<(), OverlayError> {
        match action.trim().to_ascii_lowercase().as_str() {
            "create" | "open" | "new" => {
                if let Some(existing) = self.canvases.get_mut(canvas_id) {
                    if let Some(o) = origin {
                        existing.origin = o;
                    }
                    if let Some(s) = size {
                        let w = s[0].round().max(1.0);
                        let h = s[1].round().max(1.0);
                        existing.size = [w, h];
                        existing.ink.resize(w as u32, h as u32);
                    }
                    if title.is_some() {
                        existing.title = title;
                    }
                    existing.visible = true;
                    return Ok(());
                }
                if self.canvases.len() >= MAX_CANVAS_WINDOWS {
                    return Err(OverlayError::CanvasLimitReached {
                        max: MAX_CANVAS_WINDOWS,
                    });
                }
                let o = origin.unwrap_or([0.0, 0.0]);
                let s = size.unwrap_or([self.width as f64, self.height as f64]);
                self.canvas_order.push(canvas_id.to_string());
                self.canvases
                    .insert(canvas_id.to_string(), CanvasWindow::new(canvas_id.to_string(), o, s, title));
                Ok(())
            }
            "update" | "move" | "resize" | "configure" => {
                let win = self
                    .canvases
                    .get_mut(canvas_id)
                    .ok_or_else(|| OverlayError::CanvasNotFound(canvas_id.to_string()))?;
                if let Some(o) = origin {
                    win.origin = o;
                }
                if let Some(s) = size {
                    let w = s[0].round().max(1.0);
                    let h = s[1].round().max(1.0);
                    win.size = [w, h];
                    win.ink.resize(w as u32, h as u32);
                }
                if title.is_some() {
                    win.title = title;
                }
                Ok(())
            }
            "show" => {
                let win = self
                    .canvases
                    .get_mut(canvas_id)
                    .ok_or_else(|| OverlayError::CanvasNotFound(canvas_id.to_string()))?;
                win.visible = true;
                Ok(())
            }
            "hide" => {
                let win = self
                    .canvases
                    .get_mut(canvas_id)
                    .ok_or_else(|| OverlayError::CanvasNotFound(canvas_id.to_string()))?;
                win.visible = false;
                Ok(())
            }
            "clear" => {
                let win = self
                    .canvases
                    .get_mut(canvas_id)
                    .ok_or_else(|| OverlayError::CanvasNotFound(canvas_id.to_string()))?;
                win.clear_all();
                Ok(())
            }
            "close" | "destroy" | "delete" | "remove" => {
                if canvas_id == DEFAULT_CANVAS_ID {
                    return Err(OverlayError::InvalidCanvasAction(
                        "cannot destroy default canvas".to_string(),
                    ));
                }
                if self.canvases.remove(canvas_id).is_none() {
                    return Err(OverlayError::CanvasNotFound(canvas_id.to_string()));
                }
                self.canvas_order.retain(|id| id != canvas_id);
                let removed_previews: Vec<String> = self
                    .previews
                    .iter()
                    .filter(|(_, p)| p.canvas_id == canvas_id)
                    .map(|(k, _)| k.clone())
                    .collect();
                for pid in removed_previews {
                    self.remove_preview(&pid);
                }
                Ok(())
            }
            other => Err(OverlayError::InvalidCanvasAction(other.to_string())),
        }
    }

    fn apply_clear_annotations(
        &mut self,
        drawing_id: Option<&str>,
        canvas_id: Option<&str>,
    ) -> Result<(), OverlayError> {
        match (canvas_id, drawing_id) {
            (Some(cid), Some(did)) => {
                let win = self
                    .canvases
                    .get_mut(cid)
                    .ok_or_else(|| OverlayError::CanvasNotFound(cid.to_string()))?;
                win.annotations
                    .retain(|a| a.drawing_id.as_deref() != Some(did));
            }
            (Some(cid), None) => {
                let win = self
                    .canvases
                    .get_mut(cid)
                    .ok_or_else(|| OverlayError::CanvasNotFound(cid.to_string()))?;
                win.clear_all();
            }
            (None, Some(did)) => {
                for win in self.canvases.values_mut() {
                    win.annotations
                        .retain(|a| a.drawing_id.as_deref() != Some(did));
                }
            }
            (None, None) => {
                for win in self.canvases.values_mut() {
                    win.clear_all();
                }
            }
        }
        Ok(())
    }

    fn remove_preview(&mut self, command_id: &str) -> Option<PreviewEntry> {
        self.preview_order.retain(|id| id != command_id);
        self.previews.remove(command_id)
    }

    fn build_preview_command(&self, update: &CommandUpdate) -> Option<SkydiveCommand> {
        let val = update.preview.as_ref();
        match update.command_type.as_deref() {
            Some("computer.label") => {
                let at = val
                    .and_then(|v| v.get("at"))
                    .and_then(|a| serde_json::from_value::<Point2D>(a.clone()).ok())
                    .unwrap_or(self.cursor.position);
                let text = val
                    .and_then(|v| v.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let style = val
                    .and_then(|v| v.get("style"))
                    .and_then(|s| serde_json::from_value::<DrawingStyle>(s.clone()).ok())
                    .unwrap_or_default();
                let drawing_id = val
                    .and_then(|v| v.get("drawing_id"))
                    .and_then(Value::as_str)
                    .map(String::from);
                let canvas_id = val
                    .and_then(|v| v.get("canvas_id"))
                    .and_then(Value::as_str)
                    .map(String::from);
                Some(SkydiveCommand::Label {
                    at,
                    text,
                    style,
                    drawing_id,
                    canvas_id,
                })
            }
            _ => None,
        }
    }

    fn render_annotation(&self, canvas: &mut RgbaCanvas, cmd: &SkydiveCommand) {
        match cmd {
            SkydiveCommand::Box {
                from, to, style, ..
            } => {
                let stroke = resolve_color(
                    style.stroke.as_deref().or(style.color.as_deref()),
                    Rgba::PRIMARY,
                );
                let width = style.width.unwrap_or(2.0);
                if let Some(fill) = style.fill.as_deref().and_then(parse_optional_color) {
                    canvas.fill_rect(from[0], from[1], to[0], to[1], fill);
                }
                canvas.stroke_rect(from[0], from[1], to[0], to[1], width, stroke);
            }
            SkydiveCommand::Fill {
                from, to, style, ..
            } => {
                let fill = resolve_color(
                    style.fill.as_deref().or(style.color.as_deref()),
                    Rgba::PRIMARY.with_alpha(96),
                );
                canvas.fill_rect(from[0], from[1], to[0], to[1], fill);
                if let Some(stroke) = style.stroke.as_deref().and_then(parse_optional_color) {
                    canvas.stroke_rect(
                        from[0],
                        from[1],
                        to[0],
                        to[1],
                        style.width.unwrap_or(2.0),
                        stroke,
                    );
                }
            }
            SkydiveCommand::Rect {
                from, to, style, ..
            } => {
                let fill = style.fill.as_deref().and_then(parse_optional_color);
                if let Some(f) = fill {
                    canvas.fill_rect(from[0], from[1], to[0], to[1], f);
                }
                let stroke = style
                    .stroke
                    .as_deref()
                    .or(style.color.as_deref())
                    .and_then(parse_optional_color)
                    .or(if fill.is_none() {
                        Some(Rgba::PRIMARY)
                    } else {
                        None
                    });
                if let Some(s) = stroke {
                    canvas.stroke_rect(
                        from[0],
                        from[1],
                        to[0],
                        to[1],
                        style.width.unwrap_or(2.0),
                        s,
                    );
                }
            }
            SkydiveCommand::Line {
                from, to, style, ..
            } => {
                let color = resolve_color(
                    style.stroke.as_deref().or(style.color.as_deref()),
                    Rgba::PRIMARY,
                );
                canvas.draw_line(
                    from[0],
                    from[1],
                    to[0],
                    to[1],
                    style.width.unwrap_or(2.5),
                    color,
                );
            }
            SkydiveCommand::Circle {
                center,
                radius,
                style,
                ..
            } => {
                let fill = style.fill.as_deref().and_then(parse_optional_color);
                let stroke = style
                    .stroke
                    .as_deref()
                    .or(style.color.as_deref())
                    .and_then(parse_optional_color)
                    .or(if fill.is_none() {
                        Some(Rgba::PRIMARY)
                    } else {
                        None
                    });
                canvas.draw_circle(
                    center[0],
                    center[1],
                    *radius,
                    style.width.unwrap_or(2.5),
                    stroke,
                    fill,
                );
            }
            SkydiveCommand::Arc {
                center,
                radius,
                start_degrees,
                end_degrees,
                style,
                ..
            } => {
                let color = resolve_color(
                    style.stroke.as_deref().or(style.color.as_deref()),
                    Rgba::PRIMARY,
                );
                canvas.draw_arc(
                    center[0],
                    center[1],
                    *radius,
                    *start_degrees,
                    *end_degrees,
                    style.width.unwrap_or(2.5),
                    color,
                );
            }
            SkydiveCommand::Polyline { points, style, .. } => {
                let color = resolve_color(
                    style.stroke.as_deref().or(style.color.as_deref()),
                    Rgba::PRIMARY,
                );
                canvas.draw_polyline(points, style.width.unwrap_or(2.5), color);
            }
            SkydiveCommand::Label {
                at, text, style, ..
            } => {
                let fg = resolve_color(
                    style.color.as_deref().or(style.stroke.as_deref()),
                    self.label_fg,
                );
                let bg = resolve_color(
                    style.background.as_deref().or(style.fill.as_deref()),
                    self.label_bg,
                );
                let scale = match style.text_style.as_deref() {
                    Some("large") | Some("title") | Some("heading") => 2,
                    _ => style.width.map(|w| (w / 10.0).round().clamp(1.0, 4.0) as u32).unwrap_or(1),
                };
                canvas.draw_bitmap_label(at[0], at[1], text, fg, bg, scale);
            }
            SkydiveCommand::Platter {
                from,
                to,
                radius,
                style,
                ..
            } => {
                let fill = resolve_color(
                    style.fill.as_deref().or(style.background.as_deref()),
                    DEFAULT_PLATTER_FILL,
                );
                let border = resolve_color(
                    style.stroke.as_deref().or(style.color.as_deref()),
                    DEFAULT_PLATTER_BORDER,
                );
                canvas.draw_rounded_platter(
                    from[0],
                    from[1],
                    to[0],
                    to[1],
                    radius.unwrap_or(14.0),
                    fill,
                    border,
                    style.width.unwrap_or(1.5),
                );
            }
            _ => {}
        }
    }
}

fn parse_optional_color(s: &str) -> Option<Rgba> {
    Rgba::parse(s).ok()
}

fn resolve_color(raw: Option<&str>, fallback: Rgba) -> Rgba {
    raw.and_then(parse_optional_color).unwrap_or(fallback)
}

fn classify_preview(cmd: &SkydiveCommand) -> (String, PreviewKind) {
    match cmd {
        SkydiveCommand::Ink { canvas_id, .. } => (
            canvas_id.clone().unwrap_or_else(|| DEFAULT_CANVAS_ID.to_string()),
            PreviewKind::Ink,
        ),
        SkydiveCommand::Box { canvas_id, .. }
        | SkydiveCommand::Fill { canvas_id, .. }
        | SkydiveCommand::Rect { canvas_id, .. }
        | SkydiveCommand::Line { canvas_id, .. }
        | SkydiveCommand::Circle { canvas_id, .. }
        | SkydiveCommand::Arc { canvas_id, .. }
        | SkydiveCommand::Polyline { canvas_id, .. }
        | SkydiveCommand::Label { canvas_id, .. }
        | SkydiveCommand::Platter { canvas_id, .. } => (
            canvas_id.clone().unwrap_or_else(|| DEFAULT_CANVAS_ID.to_string()),
            PreviewKind::Annotation,
        ),
        _ => (DEFAULT_CANVAS_ID.to_string(), PreviewKind::Annotation),
    }
}

fn append_text_to_command(cmd: &mut SkydiveCommand, field: Option<&str>, chunk: &str) {
    let matches_text = matches!(field, None | Some("text") | Some("label_text"));
    if !matches_text {
        return;
    }
    match cmd {
        SkydiveCommand::Label { text, .. } => text.push_str(chunk),
        SkydiveCommand::Ink { text, .. } => {
            text.get_or_insert_with(String::new).push_str(chunk);
        }
        _ => {}
    }
}

fn merge_preview_value(cmd: &mut SkydiveCommand, val: &Value) {
    match cmd {
        SkydiveCommand::Label { at, text, .. } => {
            if let Some(a) = val
                .get("at")
                .and_then(|v| serde_json::from_value::<Point2D>(v.clone()).ok())
            {
                *at = a;
            }
            if let Some(t) = val.get("text").and_then(Value::as_str) {
                *text = t.to_string();
            }
        }
        SkydiveCommand::Ink { points, text, .. } => {
            if let Some(pts) = val
                .get("points")
                .and_then(|v| serde_json::from_value::<Vec<Point2D>>(v.clone()).ok())
            {
                *points = Some(pts);
            }
            if let Some(t) = val.get("text").and_then(Value::as_str) {
                *text = Some(t.to_string());
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skydive_protocol::{CoordAxis, InkGesture, InkTool};

    #[test]
    fn enforces_max_32_canvas_windows_and_lists_them() {
        let mut scene = OverlayScene::new(640, 480);
        assert_eq!(scene.canvas_count(), 1); // "default"

        // Create 31 additional canvases -> total 32.
        for i in 1..MAX_CANVAS_WINDOWS {
            scene
                .apply_command(&SkydiveCommand::Canvas {
                    action: "create".into(),
                    canvas_id: format!("c{i}"),
                    origin: Some([i as f64 * 4.0, 0.0]),
                    size: Some([100.0, 100.0]),
                    title: Some(format!("Win {i}")),
                })
                .unwrap();
        }
        assert_eq!(scene.canvas_count(), MAX_CANVAS_WINDOWS);

        // 33rd canvas must fail.
        let err = scene
            .apply_command(&SkydiveCommand::Canvas {
                action: "create".into(),
                canvas_id: "overflow".into(),
                origin: None,
                size: None,
                title: None,
            })
            .unwrap_err();
        assert!(matches!(err, OverlayError::CanvasLimitReached { max: 32 }));

        let list = scene
            .apply_command(&SkydiveCommand::CanvasList {})
            .unwrap()
            .expect("canvas.list returns JSON");
        assert_eq!(list["canvases"].as_array().unwrap().len(), 32);

        // Closing one frees a slot.
        scene
            .apply_command(&SkydiveCommand::Canvas {
                action: "close".into(),
                canvas_id: "c1".into(),
                origin: None,
                size: None,
                title: None,
            })
            .unwrap();
        assert_eq!(scene.canvas_count(), 31);
        scene
            .apply_command(&SkydiveCommand::Canvas {
                action: "create".into(),
                canvas_id: "replacement".into(),
                origin: None,
                size: Some([80.0, 80.0]),
                title: None,
            })
            .unwrap();
        assert_eq!(scene.canvas_count(), 32);
    }

    #[test]
    fn handles_all_12_vector_and_canvas_commands() {
        let mut scene = OverlayScene::new(400, 300);
        scene.set_cursor_visible(false);

        let commands = vec![
            SkydiveCommand::Box {
                from: [10.0, 10.0],
                to: [60.0, 60.0],
                style: DrawingStyle {
                    color: Some("red".into()),
                    ..Default::default()
                },
                drawing_id: Some("d_box".into()),
                canvas_id: None,
            },
            SkydiveCommand::Fill {
                from: [70.0, 10.0],
                to: [120.0, 60.0],
                style: DrawingStyle {
                    fill: Some("blue".into()),
                    ..Default::default()
                },
                drawing_id: Some("d_fill".into()),
                canvas_id: None,
            },
            SkydiveCommand::Rect {
                from: [130.0, 10.0],
                to: [180.0, 60.0],
                style: DrawingStyle {
                    fill: Some("#00FF0080".into()),
                    stroke: Some("white".into()),
                    ..Default::default()
                },
                drawing_id: Some("d_rect".into()),
                canvas_id: None,
            },
            SkydiveCommand::Line {
                from: [10.0, 80.0],
                to: [100.0, 110.0],
                style: DrawingStyle {
                    color: Some("yellow".into()),
                    width: Some(3.0),
                    ..Default::default()
                },
                drawing_id: Some("d_line".into()),
                canvas_id: None,
            },
            SkydiveCommand::Circle {
                center: [150.0, 100.0],
                radius: 22.0,
                style: DrawingStyle {
                    stroke: Some("cyan".into()),
                    ..Default::default()
                },
                drawing_id: Some("d_circle".into()),
                canvas_id: None,
            },
            SkydiveCommand::Arc {
                center: [220.0, 100.0],
                radius: 22.0,
                start_degrees: 0.0,
                end_degrees: 200.0,
                style: DrawingStyle {
                    color: Some("orange".into()),
                    ..Default::default()
                },
                drawing_id: Some("d_arc".into()),
                canvas_id: None,
            },
            SkydiveCommand::Polyline {
                points: vec![[10.0, 150.0], [50.0, 180.0], [90.0, 140.0]],
                style: DrawingStyle {
                    color: Some("purple".into()),
                    ..Default::default()
                },
                drawing_id: Some("d_poly".into()),
                canvas_id: None,
            },
            SkydiveCommand::Label {
                at: [110.0, 150.0],
                text: "Hello".into(),
                style: DrawingStyle::default(),
                drawing_id: Some("d_label".into()),
                canvas_id: None,
            },
            SkydiveCommand::Platter {
                from: [200.0, 140.0],
                to: [340.0, 210.0],
                radius: Some(12.0),
                style: DrawingStyle::default(),
                drawing_id: Some("d_platter".into()),
                canvas_id: None,
            },
            SkydiveCommand::Canvas {
                action: "create".into(),
                canvas_id: "float1".into(),
                origin: Some([20.0, 220.0]),
                size: Some([120.0, 50.0]),
                title: Some("Sub".into()),
            },
        ];

        for cmd in &commands {
            scene.apply_command(cmd).unwrap();
        }
        let listed = scene.apply_command(&SkydiveCommand::CanvasList {}).unwrap();
        assert_eq!(listed.unwrap()["canvases"].as_array().unwrap().len(), 2);

        let frame = scene.render_composite();
        assert!(frame.count_visible_in_rect(10, 10, 60, 60) > 50);
        assert!(frame.count_visible_in_rect(70, 10, 120, 60) > 2000);
        assert!(frame.count_visible_in_rect(130, 10, 180, 60) > 2000);
        assert!(frame.count_visible_in_rect(10, 80, 102, 112) > 50);
        assert!(frame.count_visible_in_rect(126, 76, 174, 124) > 80);
        assert!(frame.count_visible_in_rect(196, 76, 244, 124) > 50);
        assert!(frame.count_visible_in_rect(10, 140, 92, 182) > 50);
        assert!(frame.count_visible_in_rect(110, 150, 160, 175) > 100);
        assert!(frame.count_visible_in_rect(200, 140, 340, 210) > 5000);
        assert!(frame.count_visible_in_rect(20, 220, 140, 270) > 1000);

        // Clear a single drawing_id.
        scene
            .apply_command(&SkydiveCommand::ClearAnnotations {
                drawing_id: Some("d_fill".into()),
                canvas_id: None,
            })
            .unwrap();
        let after_single = scene.render_composite();
        assert_eq!(after_single.count_visible_in_rect(75, 15, 115, 55), 0);
        assert!(after_single.count_visible_in_rect(10, 10, 60, 60) > 50);

        // Clear all annotations globally.
        scene
            .apply_command(&SkydiveCommand::ClearAnnotations {
                drawing_id: None,
                canvas_id: None,
            })
            .unwrap();
        let after_all = scene.render_composite();
        assert_eq!(after_all.count_visible_in_rect(0, 0, 400, 215), 0);
    }

    #[test]
    fn streaming_label_ready_and_cancelled_lifecycle() {
        let mut scene = OverlayScene::new(300, 160);
        scene.set_cursor_visible(false);

        // Begin -> Delta -> Ready for live label_text.
        scene
            .apply_update(&CommandUpdate {
                op: CommandOp::Begin,
                command_id: "lbl_ok".into(),
                input_video_capture_ntp_ms: None,
                command: None,
                command_type: Some("computer.label".into()),
                preview: Some(json!({ "at": [20.0, 20.0], "text": "He" })),
                field: Some("label_text".into()),
                append: None,
            })
            .unwrap();
        assert_eq!(scene.active_preview_count(), 1);
        assert!(scene.render_composite().count_visible_in_rect(20, 20, 100, 45) > 50);

        scene
            .apply_update(&CommandUpdate {
                op: CommandOp::Delta,
                command_id: "lbl_ok".into(),
                input_video_capture_ntp_ms: None,
                command: None,
                command_type: None,
                preview: None,
                field: Some("label_text".into()),
                append: Some("llo!".into()),
            })
            .unwrap();
        scene
            .apply_update(&CommandUpdate {
                op: CommandOp::Ready,
                command_id: "lbl_ok".into(),
                input_video_capture_ntp_ms: None,
                command: None,
                command_type: None,
                preview: None,
                field: None,
                append: None,
            })
            .unwrap();
        assert_eq!(scene.active_preview_count(), 0);
        assert!(scene.render_composite().count_visible_in_rect(20, 20, 120, 45) > 200);

        // Begin -> Delta -> Cancelled immediately erases preview.
        scene
            .apply_update(&CommandUpdate {
                op: CommandOp::Begin,
                command_id: "lbl_cancel".into(),
                input_video_capture_ntp_ms: None,
                command: Some(SkydiveCommand::Label {
                    at: [20.0, 90.0],
                    text: "Temp".into(),
                    style: DrawingStyle::default(),
                    drawing_id: None,
                    canvas_id: None,
                }),
                command_type: None,
                preview: None,
                field: None,
                append: None,
            })
            .unwrap();
        scene
            .apply_update(&CommandUpdate {
                op: CommandOp::Delta,
                command_id: "lbl_cancel".into(),
                input_video_capture_ntp_ms: None,
                command: None,
                command_type: None,
                preview: None,
                field: Some("label_text".into()),
                append: Some("...".into()),
            })
            .unwrap();
        assert!(scene.render_composite().count_visible_in_rect(20, 90, 120, 120) > 100);

        scene
            .apply_update(&CommandUpdate {
                op: CommandOp::Cancelled,
                command_id: "lbl_cancel".into(),
                input_video_capture_ntp_ms: None,
                command: None,
                command_type: None,
                preview: None,
                field: None,
                append: None,
            })
            .unwrap();
        assert_eq!(scene.active_preview_count(), 0);
        assert_eq!(scene.render_composite().count_visible_in_rect(20, 90, 120, 120), 0);
    }

    #[test]
    fn streaming_ink_preview_cancelled_erases_cleanly() {
        let mut scene = OverlayScene::new(200, 160);
        scene.set_cursor_visible(false);

        scene
            .apply_update(&CommandUpdate {
                op: CommandOp::Begin,
                command_id: "ink_prev".into(),
                input_video_capture_ntp_ms: None,
                command: Some(SkydiveCommand::Ink {
                    tool: InkTool::Pen3,
                    gesture: InkGesture::Stroke,
                    color: Some("orange".into()),
                    size: Some(8.0),
                    speed: None,
                    points: Some(vec![[20.0, 20.0], [120.0, 80.0]]),
                    text: None,
                    canvas_id: None,
                }),
                command_type: None,
                preview: None,
                field: None,
                append: None,
            })
            .unwrap();
        assert!(scene.render_composite().count_visible() > 100);

        scene
            .apply_update(&CommandUpdate {
                op: CommandOp::Cancelled,
                command_id: "ink_prev".into(),
                input_video_capture_ntp_ms: None,
                command: None,
                command_type: None,
                preview: None,
                field: None,
                append: None,
            })
            .unwrap();
        assert_eq!(scene.render_composite().count_visible(), 0);
    }

    #[test]
    fn label_theme_customization_and_cursor_confirm_commands() {
        let mut scene = OverlayScene::new(320, 200);
        scene.set_label_theme(Some("#FF0000"), Some("#00FF00")).unwrap();
        assert_eq!(
            scene.label_theme(),
            (Rgba::new(255, 0, 0, 255), Rgba::new(0, 255, 0, 255))
        );
        assert!(scene.set_label_theme(Some("invalid-color"), None).is_err());

        scene
            .apply_command(&SkydiveCommand::Label {
                at: [10.0, 10.0],
                text: "T".into(),
                style: DrawingStyle::default(),
                drawing_id: None,
                canvas_id: None,
            })
            .unwrap();
        let frame = scene.render_composite();
        // Background pill pixel should be red; text glyph pixel inside should be green.
        let pill_bg = frame.get_pixel(12, 12).unwrap();
        assert_eq!((pill_bg.r, pill_bg.g, pill_bg.b), (255, 0, 0));

        // Move and Confirm commands drive cursor and pill.
        scene
            .apply_command(&SkydiveCommand::Move {
                x: CoordAxis::Absolute(80.0),
                y: CoordAxis::Absolute(120.0),
                speed: None,
            })
            .unwrap();
        assert_eq!(scene.cursor().position, [80.0, 120.0]);
        assert!(!scene.cursor().trail().is_empty());

        scene
            .apply_command(&SkydiveCommand::Confirm {
                ms: 5000.0,
                at: [200.0, 150.0],
                action: Some("click".into()),
                title: Some("Proceed?".into()),
                text: Some("Tap Yes".into()),
            })
            .unwrap();
        assert!(scene.confirm_pill().is_some());
        scene.update_confirm_remaining(2500.0);
        assert!((scene.confirm_pill().unwrap().progress() - 0.5).abs() < 1e-6);

        scene
            .apply_command(&SkydiveCommand::CancelConfirmation {})
            .unwrap();
        assert!(scene.confirm_pill().is_none());
    }
}
