use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Axis coordinate for `computer.move` — supports absolute picture pixel or relative delta.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CoordAxis {
    Absolute(f64),
    Relative(f64),
}

impl CoordAxis {
    pub fn resolve(self, current: f64) -> f64 {
        match self {
            CoordAxis::Absolute(v) => v,
            CoordAxis::Relative(d) => current + d,
        }
    }
}

/// 2-element `[x, y]` picture-pixel coordinate used by drawing and confirm commands.
pub type Point2D = [f64; 2];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MouseButton {
    #[default]
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum DrawingStyleProfile {
    #[default]
    Original,
    Ink,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DrawingStyle {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fill: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stroke: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_style: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
}

/// 11 raster ink tools matching Skydive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InkTool {
    Pen,
    Pen2,
    Pen3,
    Pen4,
    Pen5,
    Pen6,
    Pen7,
    Bg,
    Eraser,
    Selection,
    Text1,
}

/// 10 raster ink gestures matching Skydive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InkGesture {
    Stroke,
    Hold,
    Lift,
    Move,
    Down,
    On,
    Off,
    Copy,
    Cut,
    Paste,
}

/// Complete set of 33 Skydive command primitives:
/// - 17 pointer/keyboard/flow commands
/// - 12 vector/glass/canvas annotation commands
/// - 1 raster ink command (11 tools x 10 gestures)
/// - 3 task lifecycle commands
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum SkydiveCommand {
    // 1. Pointer, keyboard, and flow control (17)
    #[serde(rename = "computer.move")]
    Move {
        x: CoordAxis,
        y: CoordAxis,
        #[serde(skip_serializing_if = "Option::is_none")]
        speed: Option<f64>,
    },
    #[serde(rename = "computer.angle")]
    Angle { degrees: f64 },
    #[serde(rename = "computer.click")]
    Click {
        #[serde(default)]
        button: MouseButton,
        #[serde(default = "default_one")]
        count: u32,
    },
    #[serde(rename = "computer.drag")]
    Drag {
        #[serde(default)]
        button: MouseButton,
        #[serde(skip_serializing_if = "Option::is_none")]
        from: Option<Point2D>,
        #[serde(skip_serializing_if = "Option::is_none")]
        to: Option<Point2D>,
        #[serde(skip_serializing_if = "Option::is_none")]
        speed: Option<f64>,
    },
    #[serde(rename = "computer.scroll")]
    Scroll {
        #[serde(default)]
        dx: i32,
        #[serde(default)]
        dy: i32,
    },
    #[serde(rename = "computer.press")]
    Press {
        #[serde(skip_serializing_if = "Option::is_none")]
        key: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        character: Option<String>,
    },
    #[serde(rename = "computer.hold")]
    Hold {
        #[serde(skip_serializing_if = "Option::is_none")]
        key: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        button: Option<MouseButton>,
    },
    #[serde(rename = "computer.hotkey")]
    Hotkey { name: String },
    #[serde(rename = "computer.text")]
    Text { text: String },
    #[serde(rename = "computer.release")]
    Release {},
    #[serde(rename = "computer.sleep")]
    Sleep {
        #[serde(skip_serializing_if = "Option::is_none")]
        ms: Option<f64>,
    },
    #[serde(rename = "computer.wait")]
    Wait { timestamp: f64 },
    #[serde(rename = "computer.confirm")]
    Confirm {
        ms: f64,
        at: Point2D,
        #[serde(skip_serializing_if = "Option::is_none")]
        action: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        text: Option<String>,
    },
    #[serde(rename = "computer.confirm.cancel")]
    CancelConfirmation {},
    #[serde(rename = "computer.stop")]
    Stop {},
    #[serde(rename = "computer.hangup")]
    Hangup {},
    #[serde(rename = "computer.inspect")]
    Inspect {},

    // 2. Vector overlays, glass platters, and canvas management (12)
    #[serde(rename = "computer.box")]
    Box {
        from: Point2D,
        to: Point2D,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.fill")]
    Fill {
        from: Point2D,
        to: Point2D,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.rect")]
    Rect {
        from: Point2D,
        to: Point2D,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.line")]
    Line {
        from: Point2D,
        to: Point2D,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.circle")]
    Circle {
        center: Point2D,
        radius: f64,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.arc")]
    Arc {
        center: Point2D,
        radius: f64,
        start_degrees: f64,
        end_degrees: f64,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.polyline")]
    Polyline {
        points: Vec<Point2D>,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.label")]
    Label {
        at: Point2D,
        text: String,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.platter")]
    Platter {
        from: Point2D,
        to: Point2D,
        #[serde(skip_serializing_if = "Option::is_none")]
        radius: Option<f64>,
        #[serde(default)]
        style: DrawingStyle,
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },
    #[serde(rename = "computer.canvas")]
    Canvas {
        action: String,
        canvas_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        origin: Option<Point2D>,
        #[serde(skip_serializing_if = "Option::is_none")]
        size: Option<Point2D>,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
    },
    #[serde(rename = "computer.canvas.list")]
    CanvasList {},
    #[serde(rename = "computer.annotations.clear")]
    ClearAnnotations {
        #[serde(skip_serializing_if = "Option::is_none")]
        drawing_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },

    // 3. Raster ink engine (1 primitive, 11 tools x 10 gestures)
    #[serde(rename = "computer.ink")]
    Ink {
        tool: InkTool,
        gesture: InkGesture,
        #[serde(skip_serializing_if = "Option::is_none")]
        color: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        size: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        speed: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        points: Option<Vec<Point2D>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        canvas_id: Option<String>,
    },

    // 4. Task lifecycle (3)
    #[serde(rename = "task.activate")]
    TaskActivate { task_id: u64 },
    #[serde(rename = "task.dismiss")]
    TaskDismiss { task_id: u64 },
    #[serde(rename = "task.finish")]
    TaskFinish { task_id: u64 },
}

impl SkydiveCommand {
    /// Returns the wire verb string (e.g. `"computer.click"`).
    pub fn command_type(&self) -> &'static str {
        match self {
            SkydiveCommand::Move { .. } => "computer.move",
            SkydiveCommand::Angle { .. } => "computer.angle",
            SkydiveCommand::Click { .. } => "computer.click",
            SkydiveCommand::Drag { .. } => "computer.drag",
            SkydiveCommand::Scroll { .. } => "computer.scroll",
            SkydiveCommand::Press { .. } => "computer.press",
            SkydiveCommand::Hold { .. } => "computer.hold",
            SkydiveCommand::Hotkey { .. } => "computer.hotkey",
            SkydiveCommand::Text { .. } => "computer.text",
            SkydiveCommand::Release {} => "computer.release",
            SkydiveCommand::Sleep { .. } => "computer.sleep",
            SkydiveCommand::Wait { .. } => "computer.wait",
            SkydiveCommand::Confirm { .. } => "computer.confirm",
            SkydiveCommand::CancelConfirmation {} => "computer.confirm.cancel",
            SkydiveCommand::Stop {} => "computer.stop",
            SkydiveCommand::Hangup {} => "computer.hangup",
            SkydiveCommand::Inspect {} => "computer.inspect",
            SkydiveCommand::Box { .. } => "computer.box",
            SkydiveCommand::Fill { .. } => "computer.fill",
            SkydiveCommand::Rect { .. } => "computer.rect",
            SkydiveCommand::Line { .. } => "computer.line",
            SkydiveCommand::Circle { .. } => "computer.circle",
            SkydiveCommand::Arc { .. } => "computer.arc",
            SkydiveCommand::Polyline { .. } => "computer.polyline",
            SkydiveCommand::Label { .. } => "computer.label",
            SkydiveCommand::Platter { .. } => "computer.platter",
            SkydiveCommand::Canvas { .. } => "computer.canvas",
            SkydiveCommand::CanvasList {} => "computer.canvas.list",
            SkydiveCommand::ClearAnnotations { .. } => "computer.annotations.clear",
            SkydiveCommand::Ink { .. } => "computer.ink",
            SkydiveCommand::TaskActivate { .. } => "task.activate",
            SkydiveCommand::TaskDismiss { .. } => "task.dismiss",
            SkydiveCommand::TaskFinish { .. } => "task.finish",
        }
    }

    pub fn is_overlay(&self) -> bool {
        matches!(
            self,
            SkydiveCommand::Box { .. }
                | SkydiveCommand::Fill { .. }
                | SkydiveCommand::Rect { .. }
                | SkydiveCommand::Line { .. }
                | SkydiveCommand::Circle { .. }
                | SkydiveCommand::Arc { .. }
                | SkydiveCommand::Polyline { .. }
                | SkydiveCommand::Label { .. }
                | SkydiveCommand::Platter { .. }
                | SkydiveCommand::Canvas { .. }
                | SkydiveCommand::CanvasList {}
                | SkydiveCommand::ClearAnnotations { .. }
                | SkydiveCommand::Ink { .. }
        )
    }

    pub fn is_task_command(&self) -> bool {
        matches!(
            self,
            SkydiveCommand::TaskActivate { .. }
                | SkydiveCommand::TaskDismiss { .. }
                | SkydiveCommand::TaskFinish { .. }
        )
    }

    /// True if this command cannot run while keys/buttons are held (`text`, `hotkey`, `confirm`).
    pub fn forbids_held_inputs(&self) -> bool {
        matches!(
            self,
            SkydiveCommand::Text { .. }
                | SkydiveCommand::Hotkey { .. }
                | SkydiveCommand::Confirm { .. }
        )
    }
}

/// Streaming command lifecycle op inside `computer.commands`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CommandOp {
    Begin,
    Delta,
    Ready,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandUpdate {
    pub op: CommandOp,
    pub command_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_video_capture_ntp_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<SkydiveCommand>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub append: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CommandStatus {
    Succeeded,
    Failed,
    Skipped,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandResult {
    pub command_id: String,
    pub status: CommandStatus,
    pub timestamp: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<Value>,
}

impl CommandResult {
    pub fn succeeded(command_id: impl Into<String>, timestamp: f64) -> Self {
        Self {
            command_id: command_id.into(),
            status: CommandStatus::Succeeded,
            timestamp,
            code: None,
            output: None,
        }
    }

    pub fn failed(
        command_id: impl Into<String>,
        timestamp: f64,
        code: impl Into<String>,
    ) -> Self {
        Self {
            command_id: command_id.into(),
            status: CommandStatus::Failed,
            timestamp,
            code: Some(code.into()),
            output: None,
        }
    }

    pub fn skipped(
        command_id: impl Into<String>,
        timestamp: f64,
        code: impl Into<String>,
    ) -> Self {
        Self {
            command_id: command_id.into(),
            status: CommandStatus::Skipped,
            timestamp,
            code: Some(code.into()),
            output: None,
        }
    }
}

fn default_one() -> u32 {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_command_serializes_with_axis_objects() {
        let cmd = SkydiveCommand::Move {
            x: CoordAxis::Absolute(960.0),
            y: CoordAxis::Relative(-20.0),
            speed: Some(1200.0),
        };
        let v = serde_json::to_value(&cmd).unwrap();
        assert_eq!(v["type"], "computer.move");
        assert_eq!(v["x"]["absolute"], 960.0);
        assert_eq!(v["y"]["relative"], -20.0);
    }

    #[test]
    fn drawing_command_serializes_with_array_points() {
        let cmd = SkydiveCommand::Box {
            from: [10.0, 20.0],
            to: [100.0, 200.0],
            style: DrawingStyle {
                color: Some("red".into()),
                ..Default::default()
            },
            drawing_id: Some("d1".into()),
            canvas_id: None,
        };
        let v = serde_json::to_value(&cmd).unwrap();
        assert_eq!(v["type"], "computer.box");
        assert_eq!(v["from"], serde_json::json!([10.0, 20.0]));
        assert_eq!(v["to"], serde_json::json!([100.0, 200.0]));
    }

    #[test]
    fn command_result_helpers_roundtrip() {
        let r = CommandResult::skipped("cmd_1", 12.5, "stale_context");
        let s = serde_json::to_string(&r).unwrap();
        let d: CommandResult = serde_json::from_str(&s).unwrap();
        assert_eq!(d.status, CommandStatus::Skipped);
        assert_eq!(d.code.as_deref(), Some("stale_context"));
    }
}
