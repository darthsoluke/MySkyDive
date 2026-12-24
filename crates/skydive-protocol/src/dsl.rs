use crate::commands::{
    CommandOp, CommandUpdate, CoordAxis, DrawingStyle, InkGesture, InkTool, MouseButton,
    SkydiveCommand,
};
use crate::error::ProtocolError;
use serde_json::json;
use uuid::Uuid;

/// Parses a single compact line-oriented DSL command into a `SkydiveCommand`.
/// Supports all 33 Skydive primitives as well as Freefall/Opensky shorthand verbs.
pub fn parse_command_line(line: &str) -> Result<SkydiveCommand, ProtocolError> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Err(ProtocolError::InvalidCommand("empty command line".into()));
    }
    let tokens = tokenize_line(trimmed)?;
    if tokens.is_empty() {
        return Err(ProtocolError::InvalidCommand("no tokens".into()));
    }
    let verb = tokens[0].to_ascii_lowercase();
    let args = &tokens[1..];

    match verb.as_str() {
        "move" => {
            if !(2..=3).contains(&args.len()) {
                return Err(ProtocolError::InvalidCommand(
                    "move requires X Y [SPEED]".into(),
                ));
            }
            let x = parse_axis(&args[0])?;
            let y = parse_axis(&args[1])?;
            let speed = if args.len() >= 3 {
                Some(parse_f64(&args[2], "speed")?)
            } else {
                None
            };
            Ok(SkydiveCommand::Move { x, y, speed })
        }
        "angle" => {
            let deg = parse_f64(req(args, 0, "angle degrees")?, "degrees")?;
            if !(-360.0..=360.0).contains(&deg) {
                return Err(ProtocolError::InvalidParameter(
                    "angle must be in [-360, 360]".into(),
                ));
            }
            Ok(SkydiveCommand::Angle { degrees: deg })
        }
        "click" => {
            let button = args
                .first()
                .map(|s| parse_button(s))
                .transpose()?
                .unwrap_or(MouseButton::Left);
            let count = args
                .get(1)
                .and_then(|s| s.strip_prefix('x').or(Some(s)))
                .map(|s| s.parse::<u32>())
                .transpose()
                .map_err(|_| ProtocolError::InvalidParameter("click count".into()))?
                .unwrap_or(1);
            if !(1..=3).contains(&count) || args.len() > 2 {
                return Err(ProtocolError::InvalidParameter(
                    "invalid click count".into(),
                ));
            }
            Ok(SkydiveCommand::Click { button, count })
        }
        "double" if args.is_empty() => Ok(SkydiveCommand::Click {
            button: MouseButton::Left,
            count: 2,
        }),
        "drag" => {
            if args.len() >= 4 {
                let from = [parse_f64(&args[0], "x1")?, parse_f64(&args[1], "y1")?];
                let to = [parse_f64(&args[2], "x2")?, parse_f64(&args[3], "y2")?];
                let speed = args.get(4).map(|s| parse_f64(s, "speed")).transpose()?;
                Ok(SkydiveCommand::Drag {
                    button: MouseButton::Left,
                    from: Some(from),
                    to: Some(to),
                    speed,
                })
            } else {
                let button = args
                    .first()
                    .map(|s| parse_button(s))
                    .transpose()?
                    .unwrap_or(MouseButton::Left);
                Ok(SkydiveCommand::Drag {
                    button,
                    from: None,
                    to: None,
                    speed: None,
                })
            }
        }
        "scroll" => {
            let (dx, dy) = if args.len() == 1 {
                (0, parse_i32(&args[0], "dy")?)
            } else {
                (
                    parse_i32(req(args, 0, "scroll dx")?, "dx")?,
                    parse_i32(req(args, 1, "scroll dy")?, "dy")?,
                )
            };
            Ok(SkydiveCommand::Scroll { dx, dy })
        }
        "press" | "hotkey" => {
            let target = req(args, 0, "key")?;
            if verb == "hotkey" || args.len() > 1 || (target.contains('+') && target.len() > 1) {
                let name = if args.iter().any(|s| s.contains('+')) {
                    args.join("").replace(' ', "")
                } else {
                    args.join("+")
                };
                return Ok(SkydiveCommand::Hotkey { name });
            }
            if target.chars().count() == 1 {
                Ok(SkydiveCommand::Press {
                    key: None,
                    character: Some(target.to_string()),
                })
            } else {
                Ok(SkydiveCommand::Press {
                    key: Some(target.to_string()),
                    character: None,
                })
            }
        }
        "hold" => {
            let target = req(args, 0, "hold target")?;
            if matches!(
                target.to_ascii_lowercase().as_str(),
                "left" | "right" | "middle"
            ) {
                Ok(SkydiveCommand::Hold {
                    key: None,
                    button: Some(parse_button(target)?),
                })
            } else if target.eq_ignore_ascii_case("mouse") {
                let btn = args
                    .get(1)
                    .map(|s| parse_button(s))
                    .transpose()?
                    .unwrap_or(MouseButton::Left);
                Ok(SkydiveCommand::Hold {
                    key: None,
                    button: Some(btn),
                })
            } else {
                Ok(SkydiveCommand::Hold {
                    key: Some(target.to_string()),
                    button: None,
                })
            }
        }
        "type" | "text" => {
            req(args, 0, "text")?;
            let content = args.join(" ");
            Ok(SkydiveCommand::Text { text: content })
        }
        "release" => Ok(SkydiveCommand::Release {}),
        "sleep" => {
            let ms = Some(parse_f64(req(args, 0, "milliseconds")?, "ms")?);
            Ok(SkydiveCommand::Sleep { ms })
        }
        "wait" => Ok(SkydiveCommand::Wait {
            timestamp: parse_f64(req(args, 0, "wait timestamp")?, "timestamp")?,
        }),
        "confirm" => {
            let ms = parse_f64(req(args, 0, "confirm ms")?, "ms")?;
            let x = parse_f64(req(args, 1, "confirm x")?, "x")?;
            let y = parse_f64(req(args, 2, "confirm y")?, "y")?;
            let title = args.get(3).cloned();
            Ok(SkydiveCommand::Confirm {
                ms,
                at: [x, y],
                action: None,
                title,
                text: None,
            })
        }
        "confirm.cancel" | "cancelconfirmation" => Ok(SkydiveCommand::CancelConfirmation {}),
        "stop" => Ok(SkydiveCommand::Stop {}),
        "hangup" => Ok(SkydiveCommand::Hangup {}),
        "inspect" => Ok(SkydiveCommand::Inspect {}),
        "box" | "fill" | "rect" | "line" | "platter" => {
            let x1 = parse_f64(req(args, 0, "x1")?, "x1")?;
            let y1 = parse_f64(req(args, 1, "y1")?, "y1")?;
            let x2 = parse_f64(req(args, 2, "x2")?, "x2")?;
            let y2 = parse_f64(req(args, 3, "y2")?, "y2")?;
            let color = args.get(4).cloned();
            let style = DrawingStyle {
                color,
                ..Default::default()
            };
            match verb.as_str() {
                "box" => Ok(SkydiveCommand::Box {
                    from: [x1, y1],
                    to: [x2, y2],
                    style,
                    drawing_id: None,
                    canvas_id: None,
                }),
                "fill" => Ok(SkydiveCommand::Fill {
                    from: [x1, y1],
                    to: [x2, y2],
                    style,
                    drawing_id: None,
                    canvas_id: None,
                }),
                "rect" => Ok(SkydiveCommand::Rect {
                    from: [x1, y1],
                    to: [x2, y2],
                    style,
                    drawing_id: None,
                    canvas_id: None,
                }),
                "line" => Ok(SkydiveCommand::Line {
                    from: [x1, y1],
                    to: [x2, y2],
                    style,
                    drawing_id: None,
                    canvas_id: None,
                }),
                _ => Ok(SkydiveCommand::Platter {
                    from: [x1, y1],
                    to: [x2, y2],
                    radius: Some(12.0),
                    style,
                    drawing_id: None,
                    canvas_id: None,
                }),
            }
        }
        "circle" => {
            let cx = parse_f64(req(args, 0, "cx")?, "cx")?;
            let cy = parse_f64(req(args, 1, "cy")?, "cy")?;
            let r = parse_f64(req(args, 2, "radius")?, "radius")?;
            let style = DrawingStyle {
                color: args.get(3).cloned(),
                ..Default::default()
            };
            Ok(SkydiveCommand::Circle {
                center: [cx, cy],
                radius: r,
                style,
                drawing_id: None,
                canvas_id: None,
            })
        }
        "arc" => {
            let cx = parse_f64(req(args, 0, "cx")?, "cx")?;
            let cy = parse_f64(req(args, 1, "cy")?, "cy")?;
            let r = parse_f64(req(args, 2, "radius")?, "radius")?;
            let start = parse_f64(req(args, 3, "start_degrees")?, "start_degrees")?;
            let end = parse_f64(req(args, 4, "end_degrees")?, "end_degrees")?;
            Ok(SkydiveCommand::Arc {
                center: [cx, cy],
                radius: r,
                start_degrees: start,
                end_degrees: end,
                style: DrawingStyle::default(),
                drawing_id: None,
                canvas_id: None,
            })
        }
        "polyline" => {
            let mut points = Vec::new();
            let mut i = 0;
            while i + 1 < args.len() {
                points.push([parse_f64(&args[i], "px")?, parse_f64(&args[i + 1], "py")?]);
                i += 2;
            }
            if points.len() < 2 {
                return Err(ProtocolError::InvalidCommand(
                    "polyline requires >= 2 points".into(),
                ));
            }
            Ok(SkydiveCommand::Polyline {
                points,
                style: DrawingStyle::default(),
                drawing_id: None,
                canvas_id: None,
            })
        }
        "label" | "say" => {
            if args.len() >= 3 {
                if let (Ok(x), Ok(y)) = (args[0].parse::<f64>(), args[1].parse::<f64>()) {
                    return Ok(SkydiveCommand::Label {
                        at: [x, y],
                        text: args[2..].join(" "),
                        style: DrawingStyle::default(),
                        drawing_id: None,
                        canvas_id: None,
                    });
                }
            }
            Ok(SkydiveCommand::Label {
                at: [40.0, 40.0],
                text: args.join(" "),
                style: DrawingStyle::default(),
                drawing_id: None,
                canvas_id: None,
            })
        }
        "canvas" => Ok(SkydiveCommand::Canvas {
            action: req(args, 0, "canvas action")?.to_string(),
            canvas_id: req(args, 1, "canvas_id")?.to_string(),
            origin: None,
            size: None,
            title: args.get(2).cloned(),
        }),
        "canvas.list" | "canvaslist" => Ok(SkydiveCommand::CanvasList {}),
        "clear" | "clearannotations" => Ok(SkydiveCommand::ClearAnnotations {
            drawing_id: args.first().cloned(),
            canvas_id: args.get(1).cloned(),
        }),
        "ink" => {
            let tool: InkTool = serde_json::from_value(json!(req(args, 0, "ink tool")?))?;
            let gesture: InkGesture = serde_json::from_value(json!(req(args, 1, "ink gesture")?))?;
            Ok(SkydiveCommand::Ink {
                tool,
                gesture,
                color: args.get(2).cloned(),
                size: args.get(3).map(|s| parse_f64(s, "size")).transpose()?,
                speed: None,
                points: None,
                text: None,
                canvas_id: None,
            })
        }
        "task.activate" => Ok(SkydiveCommand::TaskActivate {
            task_id: req(args, 0, "task_id")?
                .parse()
                .map_err(|_| ProtocolError::InvalidParameter("task_id".into()))?,
        }),
        "task.dismiss" => Ok(SkydiveCommand::TaskDismiss {
            task_id: req(args, 0, "task_id")?
                .parse()
                .map_err(|_| ProtocolError::InvalidParameter("task_id".into()))?,
        }),
        "task.finish" => Ok(SkydiveCommand::TaskFinish {
            task_id: req(args, 0, "task_id")?
                .parse()
                .map_err(|_| ProtocolError::InvalidParameter("task_id".into()))?,
        }),
        other => Err(ProtocolError::InvalidCommand(format!(
            "unknown verb: {other}"
        ))),
    }
}

/// Token-by-token streaming DSL parser that emits `begin` / `delta` / `ready` / `cancelled`
/// updates without waiting for an entire command line to finish generating.
pub struct StreamingDslParser {
    buffer: String,
    active_id: Option<String>,
    active_verb: Option<String>,
    emitted_text_len: usize,
    capture_ntp_ms: Option<u64>,
}

impl Default for StreamingDslParser {
    fn default() -> Self {
        Self::new(None)
    }
}

impl StreamingDslParser {
    pub fn new(capture_ntp_ms: Option<u64>) -> Self {
        Self {
            buffer: String::new(),
            active_id: None,
            active_verb: None,
            emitted_text_len: 0,
            capture_ntp_ms,
        }
    }

    pub fn set_capture_ntp_ms(&mut self, ntp_ms: Option<u64>) {
        self.capture_ntp_ms = ntp_ms;
    }

    /// Feeds a streamed token delta and yields any immediately dispatchable `CommandUpdate`s.
    pub fn push_token(&mut self, delta: &str) -> Vec<CommandUpdate> {
        let mut updates = Vec::new();
        for ch in delta.chars() {
            if ch == '\n' {
                if let Some(upd) = self.finalize_current_line() {
                    updates.push(upd);
                }
            } else {
                self.buffer.push(ch);
                if self.active_id.is_none() {
                    let trimmed = self.buffer.trim_start();
                    if let Some((verb, _rest)) = trimmed.split_once(' ') {
                        let v = verb.to_ascii_lowercase();
                        if matches!(v.as_str(), "type" | "text" | "label" | "say") {
                            let id = format!("cmd_{}", Uuid::new_v4().simple());
                            self.active_id = Some(id.clone());
                            self.active_verb = Some(v.clone());
                            self.emitted_text_len = 0;
                            let command_type = if matches!(v.as_str(), "type" | "text") {
                                "computer.text"
                            } else {
                                "computer.label"
                            };
                            updates.push(CommandUpdate {
                                op: CommandOp::Begin,
                                command_id: id,
                                input_video_capture_ntp_ms: self.capture_ntp_ms,
                                command: None,
                                command_type: Some(command_type.to_string()),
                                preview: Some(json!({})),
                                field: None,
                                append: None,
                            });
                        }
                    }
                } else if let Some(id) = self.active_id.as_ref() {
                    // Stream incremental text append deltas for LiveTyping and label_text preview.
                    let payload = self.current_streaming_payload();
                    if payload.len() > self.emitted_text_len
                        && payload.is_char_boundary(self.emitted_text_len)
                    {
                        let chunk = payload[self.emitted_text_len..].to_string();
                        self.emitted_text_len = payload.len();
                        if !chunk.is_empty() {
                            updates.push(CommandUpdate {
                                op: CommandOp::Delta,
                                command_id: id.clone(),
                                input_video_capture_ntp_ms: self.capture_ntp_ms,
                                command: None,
                                command_type: None,
                                preview: None,
                                field: Some("text".to_string()),
                                append: Some(chunk),
                            });
                        }
                    }
                }
            }
        }
        updates
    }

    /// Flushes any remaining partial line at end-of-stream.
    pub fn finish(&mut self) -> Vec<CommandUpdate> {
        self.finalize_current_line().into_iter().collect()
    }

    /// Cancels an active in-flight streaming command (e.g. on human interrupt or safety block).
    pub fn cancel_active(&mut self) -> Option<CommandUpdate> {
        self.buffer.clear();
        self.active_verb = None;
        self.emitted_text_len = 0;
        self.active_id.take().map(|id| CommandUpdate {
            op: CommandOp::Cancelled,
            command_id: id,
            input_video_capture_ntp_ms: self.capture_ntp_ms,
            command: None,
            command_type: None,
            preview: None,
            field: None,
            append: None,
        })
    }

    fn current_streaming_payload(&self) -> &str {
        let trimmed = self.buffer.trim_start();
        let rest = trimmed
            .split_once(' ')
            .map(|(_, r)| r)
            .unwrap_or("")
            .trim_start_matches('"');
        rest
    }

    fn finalize_current_line(&mut self) -> Option<CommandUpdate> {
        let line = std::mem::take(&mut self.buffer);
        let id = self
            .active_id
            .take()
            .unwrap_or_else(|| format!("cmd_{}", Uuid::new_v4().simple()));
        self.active_verb = None;
        self.emitted_text_len = 0;

        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("```")
            || trimmed.starts_with('#')
            || trimmed.starts_with("//")
        {
            return None;
        }
        match parse_command_line(trimmed) {
            Ok(cmd) => Some(CommandUpdate {
                op: CommandOp::Ready,
                command_id: id,
                input_video_capture_ntp_ms: self.capture_ntp_ms,
                command: Some(cmd),
                command_type: None,
                preview: None,
                field: None,
                append: None,
            }),
            Err(_) => Some(CommandUpdate {
                op: CommandOp::Cancelled,
                command_id: id,
                input_video_capture_ntp_ms: self.capture_ntp_ms,
                command: None,
                command_type: None,
                preview: None,
                field: None,
                append: None,
            }),
        }
    }
}

/// Instant local command matcher (0 model calls, ~1 ms execution) inspired by Freefall/Opensky.
#[derive(Debug, Default)]
pub struct InstantCommandMatcher {
    last_scroll_dy: Option<i32>,
}

impl InstantCommandMatcher {
    pub fn try_match(&mut self, utterance: &str) -> Option<Vec<SkydiveCommand>> {
        let norm = utterance
            .trim()
            .trim_end_matches(['.', '!', '?', '。', '！'])
            .to_ascii_lowercase();
        let cmds = match norm.as_str() {
            "scroll down" | "向下滚动" | "往下滚" => {
                self.last_scroll_dy = Some(-480);
                vec![SkydiveCommand::Scroll { dx: 0, dy: -480 }]
            }
            "scroll down a bit" | "scroll down a little" | "往下滚一点" => {
                self.last_scroll_dy = Some(-240);
                vec![SkydiveCommand::Scroll { dx: 0, dy: -240 }]
            }
            "scroll up" | "向上滚动" | "往上滚" => {
                self.last_scroll_dy = Some(480);
                vec![SkydiveCommand::Scroll { dx: 0, dy: 480 }]
            }
            "again" | "再来一次" => {
                let dy = self.last_scroll_dy?;
                vec![SkydiveCommand::Scroll { dx: 0, dy }]
            }
            "a little more" | "再多一点" => {
                let dy = self.last_scroll_dy? / 2;
                vec![SkydiveCommand::Scroll { dx: 0, dy }]
            }
            "next tab" | "下一个标签" => vec![SkydiveCommand::Hotkey {
                name: "next_tab".into(),
            }],
            "previous tab" | "prev tab" | "上一个标签" => vec![SkydiveCommand::Hotkey {
                name: "prev_tab".into(),
            }],
            "zoom in" | "放大" => vec![SkydiveCommand::Hotkey {
                name: "zoom_in".into(),
            }],
            "zoom out" | "缩小" => vec![SkydiveCommand::Hotkey {
                name: "zoom_out".into(),
            }],
            "click" | "点击" => vec![SkydiveCommand::Click {
                button: MouseButton::Left,
                count: 1,
            }],
            "double click" | "双击" => vec![SkydiveCommand::Click {
                button: MouseButton::Left,
                count: 2,
            }],
            "right click" | "右键" => vec![SkydiveCommand::Click {
                button: MouseButton::Right,
                count: 1,
            }],
            "stop" | "停止" => vec![SkydiveCommand::Stop {}],
            "clear" | "clear annotations" | "清除标注" => {
                vec![SkydiveCommand::ClearAnnotations {
                    drawing_id: None,
                    canvas_id: None,
                }]
            }
            _ if norm.starts_with("type ") => {
                let text = utterance.trim()[5..].trim().trim_matches('"').to_string();
                vec![SkydiveCommand::Text { text }]
            }
            _ if norm.starts_with("label ") => {
                let text = utterance.trim()[6..].trim().trim_matches('"').to_string();
                vec![SkydiveCommand::Label {
                    at: [64.0, 64.0],
                    text,
                    style: DrawingStyle::default(),
                    drawing_id: None,
                    canvas_id: None,
                }]
            }
            _ => return None,
        };
        Some(cmds)
    }
}

fn tokenize_line(line: &str) -> Result<Vec<String>, ProtocolError> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in line.chars() {
        if escaped {
            if !matches!(ch, '"' | '\\') {
                cur.push('\\');
            }
            cur.push(ch);
            escaped = false;
        } else if ch == '\\' && in_quotes {
            escaped = true;
        } else if ch == '"' {
            in_quotes = !in_quotes;
        } else if (ch.is_whitespace() || ch == ',') && !in_quotes {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    if in_quotes {
        return Err(ProtocolError::InvalidCommand(
            "unterminated quoted argument".into(),
        ));
    }
    Ok(tokens)
}

fn req<'a>(args: &'a [String], idx: usize, name: &str) -> Result<&'a str, ProtocolError> {
    args.get(idx)
        .map(|s| s.as_str())
        .ok_or_else(|| ProtocolError::MissingField(name.to_string()))
}

fn parse_axis(s: &str) -> Result<CoordAxis, ProtocolError> {
    if let Some(rel) = s.strip_prefix('+') {
        Ok(CoordAxis::Relative(parse_f64(rel, "relative coord")?))
    } else if s.starts_with('~') {
        Ok(CoordAxis::Relative(parse_f64(&s[1..], "relative coord")?))
    } else {
        Ok(CoordAxis::Absolute(parse_f64(s, "absolute coord")?))
    }
}

fn parse_f64(s: &str, name: &str) -> Result<f64, ProtocolError> {
    let v = s
        .parse::<f64>()
        .map_err(|_| ProtocolError::InvalidParameter(format!("{name}: {s}")))?;
    if !v.is_finite() {
        return Err(ProtocolError::InvalidParameter(format!(
            "{name} must be finite"
        )));
    }
    Ok(v)
}

fn parse_i32(s: &str, name: &str) -> Result<i32, ProtocolError> {
    s.parse::<i32>()
        .map_err(|_| ProtocolError::InvalidParameter(format!("{name}: {s}")))
}

fn parse_button(s: &str) -> Result<MouseButton, ProtocolError> {
    match s.to_ascii_lowercase().as_str() {
        "left" => Ok(MouseButton::Left),
        "right" => Ok(MouseButton::Right),
        "middle" => Ok(MouseButton::Middle),
        other => Err(ProtocolError::InvalidParameter(format!("button: {other}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_core_commands() {
        let m = parse_command_line("move 960,540 2400").unwrap();
        assert_eq!(
            m,
            SkydiveCommand::Move {
                x: CoordAxis::Absolute(960.0),
                y: CoordAxis::Absolute(540.0),
                speed: Some(2400.0),
            }
        );

        let t = parse_command_line(r#"type "Hello Skydive""#).unwrap();
        assert_eq!(
            t,
            SkydiveCommand::Text {
                text: "Hello Skydive".into()
            }
        );

        let ink = parse_command_line("ink pen3 stroke red 4").unwrap();
        assert_eq!(ink.command_type(), "computer.ink");
    }

    #[test]
    fn streaming_parser_emits_begin_delta_ready() {
        let mut parser = StreamingDslParser::new(Some(12345));
        let mut out = Vec::new();
        out.extend(parser.push_token("type "));
        out.extend(parser.push_token("\"Hel"));
        out.extend(parser.push_token("lo\""));
        out.extend(parser.push_token("\n"));
        assert!(out.iter().any(|u| u.op == CommandOp::Begin));
        assert!(out.iter().any(|u| u.op == CommandOp::Delta));
        let ready = out.iter().find(|u| u.op == CommandOp::Ready).unwrap();
        assert_eq!(
            ready.command,
            Some(SkydiveCommand::Text {
                text: "Hello".into()
            })
        );
    }

    #[test]
    fn instant_matcher_handles_en_and_zh() {
        let mut m = InstantCommandMatcher::default();
        assert_eq!(
            m.try_match("scroll down"),
            Some(vec![SkydiveCommand::Scroll { dx: 0, dy: -480 }])
        );
        assert_eq!(
            m.try_match("a little more"),
            Some(vec![SkydiveCommand::Scroll { dx: 0, dy: -240 }])
        );
        assert_eq!(
            m.try_match("向下滚动"),
            Some(vec![SkydiveCommand::Scroll { dx: 0, dy: -480 }])
        );
    }

    #[test]
    fn keeps_windows_paths_and_rejects_broken_lines() {
        assert_eq!(
            parse_command_line(r#"type "G:\dev\MySkyDive""#).unwrap(),
            SkydiveCommand::Text {
                text: r"G:\dev\MySkyDive".into()
            }
        );
        assert!(parse_command_line(r#"type "not closed"#).is_err());
        assert!(parse_command_line("click left 0").is_err());
        assert_eq!(
            parse_command_line("press ctrl+l").unwrap(),
            SkydiveCommand::Hotkey {
                name: "ctrl+l".into()
            }
        );
    }
}
