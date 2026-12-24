use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use futures_util::stream;
use parking_lot::Mutex;
use serde_json::json;
use skydive_protocol::{
    compute_tile_count, now_ntp_ms, CommandOp, CommandUpdate, CoordAxis, DrawingStyle,
    FrameTelemetryMetrics, FrameTokenTotals, InkGesture, InkTool, InstantCommandMatcher,
    MouseButton, RiskCategory, ServerEvent, SkydiveCommand,
};
use uuid::Uuid;

use crate::provider::{ModelEventStream, ModelProvider, ModelStreamEvent, ModelTurnInput};
use crate::ProviderError;

const DESTRUCTIVE_KEYWORDS: &[&str] = &[
    "delete",
    "remove all",
    "send email",
    "send mail",
    "wire transfer",
    "format disk",
    "wipe",
    "uninstall",
    "删除",
    "发送邮件",
];

const INSPECT_KEYWORDS: &[&str] = &[
    "small text",
    "tiny text",
    "inspect",
    "can't read",
    "cant read",
    "blurry",
    "fine print",
    "小字",
    "看不清",
];

const TEACH_KEYWORDS: &[&str] = &["teach", "annotate", "guide", "explain ui", "教学", "标注"];

const DRAW_KEYWORDS: &[&str] = &["draw", "ink", "sketch", "highlight stroke", "画"];

const BENCHMARK_KEYWORDS: &[&str] = &["benchmark", "moving target", "latency", "track target"];

/// Offline Skydive brain requiring zero API keys.
///
/// Checks `InstantCommandMatcher` first for local ~1 ms execution (0 tokens), then runs
/// guided demo scripts emitting streaming `begin -> delta -> ready` `CommandUpdate`s,
/// visual teaching overlays, raster ink strokes, destructive confirm gates, `inspect`,
/// moving-target latency benchmarks, and realistic `FrameTelemetryMetrics`.
#[derive(Clone)]
pub struct MockSkydiveProvider {
    model: String,
    matcher: Arc<Mutex<InstantCommandMatcher>>,
    benchmark_step: Arc<AtomicU64>,
    last_telemetry: Arc<Mutex<Option<(u64, FrameTelemetryMetrics, FrameTokenTotals)>>>,
}

impl Default for MockSkydiveProvider {
    fn default() -> Self {
        Self::new("demo")
    }
}

impl MockSkydiveProvider {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            matcher: Arc::new(Mutex::new(InstantCommandMatcher::default())),
            benchmark_step: Arc::new(AtomicU64::new(0)),
            last_telemetry: Arc::new(Mutex::new(None)),
        }
    }

    /// Returns the `FrameTelemetryMetrics` recorded during the most recent turn.
    pub fn last_telemetry(&self) -> Option<FrameTelemetryMetrics> {
        self.last_telemetry.lock().as_ref().map(|(_, m, _)| m.clone())
    }

    /// Converts the most recent telemetry snapshot into a `ServerEvent::TelemetryFrame`.
    pub fn last_telemetry_server_event(&self, frame_id: impl Into<String>) -> Option<ServerEvent> {
        let guard = self.last_telemetry.lock();
        guard
            .as_ref()
            .map(|(ntp_ms, metrics, totals)| ServerEvent::TelemetryFrame {
                frame_id: frame_id.into(),
                input_video_capture_ntp_ms: *ntp_ms,
                metrics: metrics.clone(),
                frame_token_totals: totals.clone(),
            })
    }

    /// Builds realistic `FrameTelemetryMetrics` for the given frame dimensions and mode.
    pub fn build_frame_telemetry(
        capture_ntp_ms: u64,
        picture_width: u32,
        picture_height: u32,
        is_instant_local: bool,
        first_token_ms: f64,
    ) -> FrameTelemetryMetrics {
        let (_, _, tiles) = compute_tile_count(picture_width, picture_height);
        let received_ts = capture_ntp_ms.saturating_add(if is_instant_local { 1 } else { 4 });
        let enqueued_ts = received_ts.saturating_add(1);
        let injected_ts = enqueued_ts.saturating_add(if is_instant_local { 0 } else { 5 });
        let first_tok_ts =
            injected_ts.saturating_add(first_token_ms.max(0.5).round() as u64);

        FrameTelemetryMetrics {
            input_video_queued_ts: Some(capture_ntp_ms),
            video_queue_to_send_ms: Some(if is_instant_local { 0.4 } else { 2.1 }),
            input_frame_received_ts: Some(received_ts),
            input_frame_enqueued_ts: Some(enqueued_ts),
            polling_for_input_frame_ms: Some(if is_instant_local { 0.2 } else { 1.4 }),
            wait_to_inject_ms: Some(if is_instant_local { 0.1 } else { 3.2 }),
            input_prepare_ms: Some(if is_instant_local { 0.3 } else { 4.6 }),
            input_frame_injected_ts: Some(injected_ts),
            n_input_embeddings: Some(if is_instant_local { 0 } else { tiles }),
            engine_first_token_received_ts: Some(first_tok_ts),
            inter_token_latency_ms: Some(if is_instant_local { 0.0 } else { 6.5 }),
        }
    }

    fn emit_ready(cmd: SkydiveCommand, capture_ntp_ms: u64) -> ModelStreamEvent {
        ModelStreamEvent::Command(CommandUpdate {
            op: CommandOp::Ready,
            command_id: new_cmd_id(),
            input_video_capture_ntp_ms: Some(capture_ntp_ms),
            command: Some(cmd),
            command_type: None,
            preview: None,
            field: None,
            append: None,
        })
    }

    fn emit_streaming_text_or_label(
        out: &mut Vec<ModelStreamEvent>,
        command_type: &str,
        chunks: &[&str],
        final_cmd: SkydiveCommand,
        capture_ntp_ms: u64,
    ) {
        let id = new_cmd_id();
        out.push(ModelStreamEvent::Command(CommandUpdate {
            op: CommandOp::Begin,
            command_id: id.clone(),
            input_video_capture_ntp_ms: Some(capture_ntp_ms),
            command: None,
            command_type: Some(command_type.to_string()),
            preview: Some(json!({})),
            field: None,
            append: None,
        }));
        for chunk in chunks {
            out.push(ModelStreamEvent::Command(CommandUpdate {
                op: CommandOp::Delta,
                command_id: id.clone(),
                input_video_capture_ntp_ms: Some(capture_ntp_ms),
                command: None,
                command_type: None,
                preview: None,
                field: Some("text".to_string()),
                append: Some((*chunk).to_string()),
            }));
        }
        out.push(ModelStreamEvent::Command(CommandUpdate {
            op: CommandOp::Ready,
            command_id: id,
            input_video_capture_ntp_ms: Some(capture_ntp_ms),
            command: Some(final_cmd),
            command_type: None,
            preview: None,
            field: None,
            append: None,
        }));
    }

    fn plan_turn(&self, input: &ModelTurnInput) -> Vec<ModelStreamEvent> {
        let started = Instant::now();
        let capture_ntp_ms = input.capture_ntp_ms.unwrap_or_else(now_ntp_ms);
        let (pw, ph) = input.effective_picture_size();
        let pw_f = pw as f64;
        let ph_f = ph as f64;

        // 1. Check instant local command matcher first (~1 ms, 0 tokens).
        if let Some(instant_cmds) = self.matcher.lock().try_match(&input.prompt) {
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            let mut events: Vec<ModelStreamEvent> = instant_cmds
                .into_iter()
                .map(|c| Self::emit_ready(c, capture_ntp_ms))
                .collect();
            events.push(ModelStreamEvent::Done {
                input_tokens: 0,
                output_tokens: 0,
                first_token_ms: Some(elapsed_ms.max(0.05)),
            });
            let metrics =
                Self::build_frame_telemetry(capture_ntp_ms, pw, ph, true, elapsed_ms.max(0.05));
            *self.last_telemetry.lock() = Some((
                capture_ntp_ms,
                metrics,
                FrameTokenTotals {
                    input_tokens: 0,
                    output_tokens: 0,
                },
            ));
            return events;
        }

        let norm = input.prompt.trim().to_ascii_lowercase();
        let mut events = Vec::new();
        let (input_tokens, output_tokens) = if contains_any(&norm, DESTRUCTIVE_KEYWORDS) {
            let target = [pw_f * 0.55, ph_f * 0.58];
            let check_id = format!("chk_{}", Uuid::new_v4().simple());
            events.push(ModelStreamEvent::SafetyNotice {
                check_id,
                category: Some(RiskCategory::AutoReview),
                outcome: None,
                message: Some(
                    "Potentially destructive action detected; waiting for explicit local confirmation."
                        .into(),
                ),
            });
            events.push(ModelStreamEvent::TextDelta(
                "Paused before destructive action — please confirm locally.".into(),
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Move {
                    x: CoordAxis::Absolute(target[0]),
                    y: CoordAxis::Absolute(target[1]),
                    speed: None,
                },
                capture_ntp_ms,
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Confirm {
                    ms: 15_000.0,
                    at: target,
                    action: Some(input.prompt.trim().to_string()),
                    title: Some("Confirm action".into()),
                    text: Some("This action may permanently modify or send data.".into()),
                },
                capture_ntp_ms,
            ));
            (412, 46)
        } else if contains_any(&norm, INSPECT_KEYWORDS) {
            events.push(ModelStreamEvent::TextDelta(
                "Switching to high-resolution inspect capture (2048 patches).".into(),
            ));
            events.push(Self::emit_ready(SkydiveCommand::Inspect {}, capture_ntp_ms));
            Self::emit_streaming_text_or_label(
                &mut events,
                "computer.label",
                &["Inspecting ", "small text ", "at high resolution"],
                SkydiveCommand::Label {
                    at: [pw_f * 0.12, ph_f * 0.12],
                    text: "Inspecting small text at high resolution".into(),
                    style: DrawingStyle {
                        color: Some("cyan".into()),
                        ..Default::default()
                    },
                    drawing_id: Some("mock_inspect_label".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            );
            (640, 32)
        } else if contains_any(&norm, TEACH_KEYWORDS) {
            let cx = pw_f * 0.5;
            let cy = ph_f * 0.45;
            events.push(ModelStreamEvent::TextDelta(
                "Drawing visual teaching overlay (platter + circle + label).".into(),
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Platter {
                    from: [cx - 170.0, cy - 110.0],
                    to: [cx + 170.0, cy + 110.0],
                    radius: Some(16.0),
                    style: DrawingStyle {
                        fill: Some("secondary".into()),
                        color: Some("primary".into()),
                        width: Some(2.0),
                        ..Default::default()
                    },
                    drawing_id: Some("teach_platter".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Circle {
                    center: [cx, cy],
                    radius: 44.0,
                    style: DrawingStyle {
                        color: Some("orange".into()),
                        width: Some(3.0),
                        ..Default::default()
                    },
                    drawing_id: Some("teach_circle".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            ));
            Self::emit_streaming_text_or_label(
                &mut events,
                "computer.label",
                &["Step 1: ", "Click ", "this highlighted control"],
                SkydiveCommand::Label {
                    at: [cx - 130.0, cy + 62.0],
                    text: "Step 1: Click this highlighted control".into(),
                    style: DrawingStyle {
                        color: Some("white".into()),
                        background: Some("primary".into()),
                        ..Default::default()
                    },
                    drawing_id: Some("teach_label".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            );
            (512, 68)
        } else if contains_any(&norm, DRAW_KEYWORDS) {
            let x0 = pw_f * 0.30;
            let y0 = ph_f * 0.40;
            let points = vec![
                [x0, y0],
                [x0 + 80.0, y0 - 40.0],
                [x0 + 180.0, y0 + 25.0],
                [x0 + 260.0, y0 - 15.0],
            ];
            events.push(ModelStreamEvent::TextDelta(
                "Sketching raster ink highlight stroke.".into(),
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Ink {
                    tool: InkTool::Pen3,
                    gesture: InkGesture::Stroke,
                    color: Some("red".into()),
                    size: Some(4.0),
                    speed: Some(4.0),
                    points: Some(points),
                    text: None,
                    canvas_id: None,
                },
                capture_ntp_ms,
            ));
            Self::emit_streaming_text_or_label(
                &mut events,
                "computer.label",
                &["Ink ", "stroke ", "complete"],
                SkydiveCommand::Label {
                    at: [x0, y0 - 60.0],
                    text: "Ink stroke complete".into(),
                    style: DrawingStyle {
                        color: Some("red".into()),
                        ..Default::default()
                    },
                    drawing_id: Some("mock_ink_label".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            );
            (480, 52)
        } else if contains_any(&norm, BENCHMARK_KEYWORDS) {
            let step = self.benchmark_step.fetch_add(1, Ordering::Relaxed);
            let angle = (step as f64) * 0.65;
            let tx = (pw_f * 0.5 + pw_f * 0.25 * angle.cos()).round();
            let ty = (ph_f * 0.5 + ph_f * 0.22 * (angle * 1.5).sin()).round();
            let label_text = format!("Target #{step} @ ({tx:.0}, {ty:.0})");
            events.push(Self::emit_ready(
                SkydiveCommand::Move {
                    x: CoordAxis::Absolute(tx),
                    y: CoordAxis::Absolute(ty),
                    speed: Some(5_200.0),
                },
                capture_ntp_ms,
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Circle {
                    center: [tx, ty],
                    radius: 26.0,
                    style: DrawingStyle {
                        color: Some("green".into()),
                        width: Some(2.5),
                        ..Default::default()
                    },
                    drawing_id: Some("bench_target".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            ));
            Self::emit_streaming_text_or_label(
                &mut events,
                "computer.label",
                &["Target ", "locked"],
                SkydiveCommand::Label {
                    at: [tx + 30.0, ty - 10.0],
                    text: label_text,
                    style: DrawingStyle {
                        color: Some("green".into()),
                        ..Default::default()
                    },
                    drawing_id: Some("bench_label".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            );
            (256, 38)
        } else {
            // Default guided "demo" turn: platter + circle + streaming label_text + LiveTyping.
            let cx = pw_f * 0.5;
            let cy = ph_f * 0.5;
            events.push(ModelStreamEvent::TextDelta(
                "Running offline Skydive demo script.".into(),
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Platter {
                    from: [cx - 180.0, cy - 80.0],
                    to: [cx + 180.0, cy + 80.0],
                    radius: Some(14.0),
                    style: DrawingStyle {
                        fill: Some("secondary".into()),
                        color: Some("blue".into()),
                        ..Default::default()
                    },
                    drawing_id: Some("demo_platter".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Circle {
                    center: [cx - 120.0, cy],
                    radius: 24.0,
                    style: DrawingStyle {
                        color: Some("cyan".into()),
                        width: Some(3.0),
                        ..Default::default()
                    },
                    drawing_id: Some("demo_circle".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            ));
            Self::emit_streaming_text_or_label(
                &mut events,
                "computer.label",
                &["Skydive ", "offline ", "demo ready"],
                SkydiveCommand::Label {
                    at: [cx - 80.0, cy - 16.0],
                    text: "Skydive offline demo ready".into(),
                    style: DrawingStyle {
                        color: Some("white".into()),
                        ..Default::default()
                    },
                    drawing_id: Some("demo_label".into()),
                    canvas_id: None,
                },
                capture_ntp_ms,
            );
            events.push(Self::emit_ready(
                SkydiveCommand::Move {
                    x: CoordAxis::Absolute(cx),
                    y: CoordAxis::Absolute(cy),
                    speed: None,
                },
                capture_ntp_ms,
            ));
            events.push(Self::emit_ready(
                SkydiveCommand::Click {
                    button: MouseButton::Left,
                    count: 1,
                },
                capture_ntp_ms,
            ));
            Self::emit_streaming_text_or_label(
                &mut events,
                "computer.text",
                &["Hello ", "from ", "Skydive!"],
                SkydiveCommand::Text {
                    text: "Hello from Skydive!".into(),
                },
                capture_ntp_ms,
            );
            (512, 92)
        };

        let first_token_ms = (started.elapsed().as_secs_f64() * 1000.0).max(1.2);
        let metrics = Self::build_frame_telemetry(capture_ntp_ms, pw, ph, false, first_token_ms);
        *self.last_telemetry.lock() = Some((
            capture_ntp_ms,
            metrics,
            FrameTokenTotals {
                input_tokens,
                output_tokens,
            },
        ));

        events.push(ModelStreamEvent::Done {
            input_tokens,
            output_tokens,
            first_token_ms: Some(first_token_ms),
        });
        events
    }
}

#[async_trait]
impl ModelProvider for MockSkydiveProvider {
    fn name(&self) -> &str {
        &self.model
    }

    fn supports_streaming_vision(&self) -> bool {
        true
    }

    async fn stream_turn(&self, input: ModelTurnInput) -> Result<ModelEventStream, ProviderError> {
        let events = self.plan_turn(&input).into_iter().map(Ok);
        Ok(Box::pin(stream::iter(events)))
    }
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn new_cmd_id() -> String {
    format!("cmd_{}", Uuid::new_v4().simple())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;

    async fn collect_events(
        provider: &MockSkydiveProvider,
        prompt: &str,
    ) -> Vec<ModelStreamEvent> {
        let mut s = provider
            .stream_turn(ModelTurnInput::from_prompt(prompt))
            .await
            .unwrap();
        let mut out = Vec::new();
        while let Some(item) = s.next().await {
            out.push(item.unwrap());
        }
        out
    }

    #[tokio::test]
    async fn instant_command_uses_zero_tokens_and_remembers_scroll() {
        let p = MockSkydiveProvider::default();
        let evs = collect_events(&p, "scroll down").await;
        assert!(evs.iter().any(|e| matches!(
            e,
            ModelStreamEvent::Command(CommandUpdate {
                op: CommandOp::Ready,
                command: Some(SkydiveCommand::Scroll { dx: 0, dy: -480 }),
                ..
            })
        )));
        assert!(evs.iter().any(|e| matches!(
            e,
            ModelStreamEvent::Done {
                input_tokens: 0,
                output_tokens: 0,
                ..
            }
        )));

        let again = collect_events(&p, "a little more").await;
        assert!(again.iter().any(|e| matches!(
            e,
            ModelStreamEvent::Command(CommandUpdate {
                op: CommandOp::Ready,
                command: Some(SkydiveCommand::Scroll { dx: 0, dy: -240 }),
                ..
            })
        )));
        assert_eq!(p.last_telemetry().unwrap().n_input_embeddings, Some(0));
    }

    #[tokio::test]
    async fn demo_emits_streaming_begin_delta_ready_for_label_and_text() {
        let p = MockSkydiveProvider::default();
        let evs = collect_events(&p, "demo").await;

        let ops: Vec<CommandOp> = evs
            .iter()
            .filter_map(|e| match e {
                ModelStreamEvent::Command(u) => Some(u.op),
                _ => None,
            })
            .collect();
        assert!(ops.contains(&CommandOp::Begin));
        assert!(ops.contains(&CommandOp::Delta));
        assert!(ops.contains(&CommandOp::Ready));

        assert!(evs.iter().any(|e| matches!(
            e,
            ModelStreamEvent::Command(CommandUpdate {
                op: CommandOp::Ready,
                command: Some(SkydiveCommand::Text { text }),
                ..
            }) if text == "Hello from Skydive!"
        )));

        let tel = p.last_telemetry().unwrap();
        assert!(tel.input_prepare_ms.unwrap() > 0.0);
        assert!(tel.wait_to_inject_ms.unwrap() > 0.0);
        assert!(tel.n_input_embeddings.unwrap() > 0);
        assert!(p.last_telemetry_server_event("f_1").is_some());
    }

    #[tokio::test]
    async fn teach_emits_platter_circle_and_label() {
        let p = MockSkydiveProvider::default();
        let evs = collect_events(&p, "teach me this dialog").await;
        let types: Vec<&str> = evs
            .iter()
            .filter_map(|e| match e {
                ModelStreamEvent::Command(CommandUpdate {
                    op: CommandOp::Ready,
                    command: Some(c),
                    ..
                }) => Some(c.command_type()),
                _ => None,
            })
            .collect();
        assert!(types.contains(&"computer.platter"));
        assert!(types.contains(&"computer.circle"));
        assert!(types.contains(&"computer.label"));
    }

    #[tokio::test]
    async fn draw_emits_ink_stroke() {
        let p = MockSkydiveProvider::default();
        let evs = collect_events(&p, "draw an underline").await;
        assert!(evs.iter().any(|e| matches!(
            e,
            ModelStreamEvent::Command(CommandUpdate {
                op: CommandOp::Ready,
                command: Some(SkydiveCommand::Ink {
                    tool: InkTool::Pen3,
                    gesture: InkGesture::Stroke,
                    points: Some(pts),
                    ..
                }),
                ..
            }) if pts.len() >= 3
        )));
    }

    #[tokio::test]
    async fn destructive_prompt_emits_safety_notice_and_confirm() {
        let p = MockSkydiveProvider::default();
        let evs = collect_events(&p, "delete all backups and send email").await;
        assert!(evs
            .iter()
            .any(|e| matches!(e, ModelStreamEvent::SafetyNotice { .. })));
        assert!(evs.iter().any(|e| matches!(
            e,
            ModelStreamEvent::Command(CommandUpdate {
                op: CommandOp::Ready,
                command: Some(SkydiveCommand::Confirm { .. }),
                ..
            })
        )));
    }

    #[tokio::test]
    async fn small_text_triggers_inspect() {
        let p = MockSkydiveProvider::default();
        let evs = collect_events(&p, "there is small text in the footer").await;
        assert!(evs.iter().any(|e| matches!(
            e,
            ModelStreamEvent::Command(CommandUpdate {
                op: CommandOp::Ready,
                command: Some(SkydiveCommand::Inspect {}),
                ..
            })
        )));
    }

    #[tokio::test]
    async fn benchmark_moves_target_across_steps() {
        let p = MockSkydiveProvider::default();
        let e1 = collect_events(&p, "benchmark moving target").await;
        let e2 = collect_events(&p, "benchmark moving target").await;
        let find_move = |evs: &[ModelStreamEvent]| {
            evs.iter().find_map(|e| match e {
                ModelStreamEvent::Command(CommandUpdate {
                    op: CommandOp::Ready,
                    command: Some(SkydiveCommand::Move { x, y, .. }),
                    ..
                }) => Some((*x, *y)),
                _ => None,
            })
        };
        assert_ne!(find_move(&e1), find_move(&e2));
    }
}
