use futures_util::StreamExt;
use parking_lot::Mutex;
use skydive_media::{DxgiCapturer, GdiCapturer, ScreenCapturer};
use skydive_overlay::OverlayScene;
use skydive_protocol::{
    compute_tile_count, CursorSpeedPreset, ReasoningEffort, SleepMode, SKYDIVE_WEBRTC_FIELD_TRIALS,
};
use skydive_providers::{
    build_provider_with_options, default_codex_auth_path, load_env_credentials, McpServer,
    ModelProvider, ModelStreamEvent, ModelTurnInput,
};
use skydive_runtime::{
    Camera, RuntimeEvent, RuntimeMcpHost, RuntimeOptions, SkydiveRuntime, Snapshot,
};
use skydive_safety_storage::SafetyAuditStats;
use skydive_transport::{
    detect_windows_proxy_tun_conflict, parse_field_trials,
    start_local_signaling_server_with_config, LocalGatewayConfig, LocalSignalingServer,
    ProxyConfig,
};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::watch;
use tokio::sync::{mpsc, oneshot};

use crate::config::ProviderProfile;

/// RGBA frame ready to upload straight into an `egui::ColorImage` texture.
#[derive(Debug, Clone)]
pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub tiles: u32,
    pub jpeg_kb: usize,
    pub capture_ms: f64,
    pub is_live_screen: bool,
}

#[derive(Debug, Clone)]
pub struct DoctorSnapshot {
    pub os: String,
    pub arch: String,
    pub dxgi_status: String,
    pub gdi_status: String,
    pub audio_status: String,
    pub proxy_conflict: bool,
    pub proxy_warnings: Vec<String>,
    pub field_trials_ok: bool,
    pub codex_oauth_found: bool,
    pub env_keys_summary: String,
}

#[derive(Debug, Clone)]
pub struct PendingConfirmRequest {
    pub title: String,
    pub description: String,
    pub command_summary: String,
}

#[derive(Debug, Clone)]
pub struct RunAgentRequest {
    pub profile: ProviderProfile,
    pub goal: String,
    pub target_window: String,
    pub voice: bool,
    pub observe_only: bool,
    pub live: bool,
    pub show_overlay: bool,
    pub inspect_hd: bool,
    pub max_steps: usize,
    pub step_delay_ms: u64,
    pub cursor_preset: CursorSpeedPreset,
    pub sleep_mode: SleepMode,
    pub reasoning_effort: ReasoningEffort,
    pub jpeg_quality: u8,
    pub custom_instructions: String,
}

#[derive(Debug, Clone)]
pub enum WorkerCmd {
    CapturePreview {
        live: bool,
        inspect_hd: bool,
        jpeg_quality: u8,
    },
    PingProvider {
        profile: ProviderProfile,
    },
    RunAgent(RunAgentRequest),
    ConfirmDecision(bool),
    RunDoctor,
    StartGateway {
        port: u16,
    },
    StopGateway,
    StartMcpHttp {
        target_window: String,
        live: bool,
        observe_only: bool,
        port: u16,
        bearer_token: String,
    },
    StopMcpHttp,
}

#[derive(Debug, Clone)]
pub enum LogLevel {
    Info,
    Action,
    Safety,
    Success,
    Error,
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub timestamp: String,
    pub level: LogLevel,
    pub message: String,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Log(LogEntry),
    Preview(PreviewFrame),
    BusyChanged(bool),
    Paused(Option<String>),
    PingResult {
        ok: bool,
        latency_ms: f64,
        detail: String,
    },
    SafetyStats(SafetyAuditStats),
    ConfirmPrompt(Option<PendingConfirmRequest>),
    Doctor(DoctorSnapshot),
    GatewayStatus(Option<String>),
    McpStatus(Option<String>),
}

/// Non-blocking handle connecting the 60 fps `eframe` UI to the background Tokio engine.
pub struct AgentWorker {
    cmd_tx: mpsc::UnboundedSender<WorkerCmd>,
    event_rx: mpsc::UnboundedReceiver<WorkerEvent>,
    cancel_flag: watch::Sender<bool>,
    pause: watch::Sender<Option<&'static str>>,
    latest: Arc<Mutex<Option<PreviewFrame>>>,
    confirm_waiter: Arc<Mutex<Option<oneshot::Sender<bool>>>>,
}

impl AgentWorker {
    pub fn spawn(repaint_ctx: Option<egui::Context>) -> Self {
        let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<WorkerCmd>();
        let (event_tx, event_rx) = mpsc::unbounded_channel::<WorkerEvent>();
        let cancel_flag = watch::channel(false).0;
        let pause = watch::channel(None).0;
        let pause_bg = pause.clone();
        let latest = Arc::new(Mutex::new(None));
        let slot = latest.clone();
        let confirm_waiter: Arc<Mutex<Option<oneshot::Sender<bool>>>> = Arc::new(Mutex::new(None));

        let cancel_bg = cancel_flag.clone();
        let confirm_bg = confirm_waiter.clone();

        std::thread::Builder::new()
            .name("myskydive-worker".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build()
                    .expect("failed to build Tokio runtime for MySkyDive GUI");

                let emit = move |ev: WorkerEvent| {
                    match ev {
                        WorkerEvent::Preview(frame) => *slot.lock()=Some(frame),
                        other => { let _=event_tx.send(other); }
                    }
                    if let Some(ref ctx) = repaint_ctx {
                        ctx.request_repaint();
                    }
                };

                rt.block_on(async move {
                    let mut _gateway: Option<LocalSignalingServer> = None;
                    let mut mcp_task: Option<tokio::task::JoinHandle<()>> = None;

                    while let Some(cmd) = cmd_rx.recv().await {
                        match cmd {
                            WorkerCmd::CapturePreview {
                                live,
                                inspect_hd,
                                jpeg_quality,
                            } => match Camera::new(live,jpeg_quality).and_then(|mut c|c.grab(inspect_hd)) {
                                Ok(snap) => {
                                    emit(WorkerEvent::Preview(preview(&snap,live,None)));
                                }
                                Err(e) => {
                                    emit(WorkerEvent::Log(log_entry(
                                        LogLevel::Error,
                                        format!("Capture failed: {e}"),
                                    )));
                                }
                            },
                            WorkerCmd::PingProvider { profile } => {
                                emit(WorkerEvent::BusyChanged(true));
                                let t0 = Instant::now();
                                let mut stop=cancel_bg.subscribe();
                                let res = tokio::select!{
                                    _=stop.wait_for(|v|*v)=>Err(anyhow::anyhow!("stopped")),
                                    r=tokio::time::timeout(std::time::Duration::from_secs(20),ping_provider(&profile))=>r.unwrap_or_else(|_|Err(anyhow::anyhow!("ping timeout")))
                                };
                                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                match res {
                                    Ok(detail) => {
                                        emit(WorkerEvent::Log(log_entry(
                                            LogLevel::Success,
                                            format!("Ping OK ({:.0} ms): {detail}", ms),
                                        )));
                                        emit(WorkerEvent::PingResult {
                                            ok: true,
                                            latency_ms: ms,
                                            detail,
                                        });
                                    }
                                    Err(err) => {
                                        emit(WorkerEvent::Log(log_entry(
                                            LogLevel::Error,
                                            format!("Ping FAILED ({:.0} ms): {err}", ms),
                                        )));
                                        emit(WorkerEvent::PingResult {
                                            ok: false,
                                            latency_ms: ms,
                                            detail: err.to_string(),
                                        });
                                    }
                                }
                                emit(WorkerEvent::BusyChanged(false));
                            }
                            WorkerCmd::RunAgent(req) => {
                                emit(WorkerEvent::BusyChanged(true));
                                let result=run_agent_task(req,cancel_bg.clone(),pause_bg.clone(),confirm_bg.clone(),emit.clone()).await;
                                if let Err(e)=result {
                                    let level=if *cancel_bg.borrow(){LogLevel::Safety}else{LogLevel::Error};
                                    emit(WorkerEvent::Log(log_entry(level, format!("{e:#}"))));
                                }
                                confirm_bg.lock().take();
                                emit(WorkerEvent::ConfirmPrompt(None));
                                emit(WorkerEvent::BusyChanged(false));
                            }
                            WorkerCmd::ConfirmDecision(_)=>unreachable!(),
                            WorkerCmd::RunDoctor => {
                                let snap = collect_doctor_snapshot();
                                emit(WorkerEvent::Doctor(snap));
                            }
                            WorkerCmd::StartGateway { port } => {
                                drop(_gateway.take());
                                let mut cfg = LocalGatewayConfig::default();
                                cfg.bind_addr = SocketAddr::from(([127, 0, 0, 1], port));
                                match start_local_signaling_server_with_config(cfg).await {
                                    Ok(srv) => {
                                        let url = srv.endpoint_url.clone();
                                        _gateway = Some(srv);
                                        emit(WorkerEvent::GatewayStatus(Some(url.clone())));
                                        emit(WorkerEvent::Log(log_entry(
                                            LogLevel::Success,
                                            format!("Local /realtime/sd gateway started at {url}"),
                                        )));
                                    }
                                    Err(e) => {
                                        emit(WorkerEvent::Log(log_entry(
                                            LogLevel::Error,
                                            format!("Gateway failed to start: {e}"),
                                        )));
                                    }
                                }
                            }
                            WorkerCmd::StopGateway => {
                                drop(_gateway.take());
                                emit(WorkerEvent::GatewayStatus(None));
                                emit(WorkerEvent::Log(log_entry(
                                    LogLevel::Info,
                                    "Local /realtime/sd gateway stopped.",
                                )));
                            }
                            WorkerCmd::StartMcpHttp {port,bearer_token,live,observe_only,target_window} => {
                                if mcp_task.is_some() {continue;}
                                let mut runtime=match SkydiveRuntime::new(RuntimeOptions{live,..Default::default()}) {
                                    Ok(r)=>r,
                                    Err(e)=>{emit(WorkerEvent::Log(log_entry(LogLevel::Error,e.to_string())));continue;}
                                };
                                runtime.cancel=cancel_bg.clone();
                                runtime.target_window=target_window;
                                runtime.capture_desktop|=observe_only;
                                runtime.notify=Some(runtime_events(runtime.capture_desktop,confirm_bg.clone(),emit.clone()));
                                let srv=Arc::new(McpServer::new(Arc::new(RuntimeMcpHost::new(Arc::new(runtime)))));
                                let serve=match skydive_providers::bind_http(srv,port,bearer_token).await {
                                    Ok(f)=>f,
                                    Err(e)=>{emit(WorkerEvent::Log(log_entry(LogLevel::Error,e.to_string())));continue;}
                                };
                                let url=format!("http://127.0.0.1:{port}/mcp");
                                let report=emit.clone();
                                mcp_task=Some(tokio::spawn(async move {
                                    if let Err(e)=serve.await { report(WorkerEvent::Log(log_entry(LogLevel::Error,e.to_string()))); }
                                    report(WorkerEvent::McpStatus(None));
                                }));
                                emit(WorkerEvent::McpStatus(Some(url.clone())));
                                emit(WorkerEvent::Log(log_entry(
                                    LogLevel::Success,
                                    format!("MCP HTTP server listening on {url} (Bearer auth active)"),
                                )));
                            }
                            WorkerCmd::StopMcpHttp => {
                                cancel_bg.send_replace(true);
                                confirm_bg.lock().take();
                                emit(WorkerEvent::ConfirmPrompt(None));
                                if let Some(h) = mcp_task.take() {
                                    h.abort();
                                }
                                emit(WorkerEvent::McpStatus(None));
                                emit(WorkerEvent::Log(log_entry(
                                    LogLevel::Info,
                                    "MCP HTTP server stopped.",
                                )));
                            }
                        }
                    }
                });
            })
            .expect("failed to spawn worker thread");

        Self {
            latest,
            cmd_tx,
            event_rx,
            cancel_flag,
            pause,
            confirm_waiter,
        }
    }

    pub fn send(&self, cmd: WorkerCmd) {
        if let WorkerCmd::ConfirmDecision(value) = cmd {
            if let Some(tx) = self.confirm_waiter.lock().take() {
                let _ = tx.send(value);
            }
            return;
        }
        if matches!(
            cmd,
            WorkerCmd::RunAgent(_)
                | WorkerCmd::StartMcpHttp { .. }
                | WorkerCmd::PingProvider { .. }
        ) {
            self.pause.send_replace(None);
            self.cancel_flag.send_replace(false);
        }
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn pause(&self) {
        self.pause.send_replace(Some("manual_pause"));
    }
    pub fn emergency_stop(&self) {
        self.cancel_flag.send_replace(true);
        if let Some(tx) = self.confirm_waiter.lock().take() {
            let _ = tx.send(false);
        }
    }

    pub fn poll_events(&mut self) -> Vec<WorkerEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.event_rx.try_recv() {
            out.push(ev);
        }
        if let Some(frame) = self.latest.lock().take() {
            out.push(WorkerEvent::Preview(frame));
        }
        out
    }
}

impl Drop for AgentWorker {
    fn drop(&mut self) {
        self.emergency_stop();
    }
}

fn log_entry(level: LogLevel, message: impl Into<String>) -> LogEntry {
    LogEntry {
        timestamp: chrono::Local::now().format("%H:%M:%S%.3f").to_string(),
        level,
        message: message.into(),
    }
}

fn bgra_to_rgba(bgra: &[u8]) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(bgra.len());
    for px in bgra.chunks_exact(4) {
        rgba.push(px[2]);
        rgba.push(px[1]);
        rgba.push(px[0]);
        rgba.push(255);
    }
    rgba
}

fn composite_overlay_onto_rgba(base: &mut [u8], base_w: u32, base_h: u32, scene: &OverlayScene) {
    let ov = scene.render_composite();
    if ov.width() != base_w || ov.height() != base_h {
        return;
    }
    let ov_bytes = ov.as_bytes();
    for (dst, src) in base.chunks_exact_mut(4).zip(ov_bytes.chunks_exact(4)) {
        let sa = src[3] as u32;
        if sa == 0 {
            continue;
        }
        if sa == 255 {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = 255;
        } else {
            let inv = 255 - sa;
            dst[0] = ((src[0] as u32 * sa + dst[0] as u32 * inv) / 255) as u8;
            dst[1] = ((src[1] as u32 * sa + dst[1] as u32 * inv) / 255) as u8;
            dst[2] = ((src[2] as u32 * sa + dst[2] as u32 * inv) / 255) as u8;
            dst[3] = 255;
        }
    }
}

fn preview(snap: &Snapshot, live: bool, scene: Option<&OverlayScene>) -> PreviewFrame {
    let frame = &snap.frame;
    let (width, height) = (frame.width, frame.height);
    let mut rgba = bgra_to_rgba(&frame.pixels);
    if let Some(scene) = scene {
        composite_overlay_onto_rgba(&mut rgba, width, height, scene);
    }
    PreviewFrame {
        width,
        height,
        rgba,
        tiles: compute_tile_count(width, height).2,
        jpeg_kb: snap.jpeg_bytes / 1024,
        capture_ms: snap.capture_ms,
        is_live_screen: live,
    }
}

type Waiter = Arc<Mutex<Option<oneshot::Sender<bool>>>>;
fn runtime_events(
    live: bool,
    waiter: Waiter,
    emit: impl Fn(WorkerEvent) + Send + Sync + 'static,
) -> Arc<dyn Fn(RuntimeEvent) + Send + Sync> {
    let last = Mutex::new(None::<Arc<Snapshot>>);
    let overlay = Mutex::new(None::<Arc<Mutex<OverlayScene>>>);
    Arc::new(move |ev| match ev {
        RuntimeEvent::Connected(ms) => emit(WorkerEvent::Log(log_entry(
            LogLevel::Info,
            format!("Duplex connected · {ms:.0} ms"),
        ))),
        RuntimeEvent::Frame(snap) => {
            let mut last = last.lock();
            if last
                .as_ref()
                .is_some_and(|s| s.started.elapsed().as_millis() < 100)
            {
                return;
            }
            let scene = overlay.lock().clone();
            emit(WorkerEvent::Preview(preview(
                &snap,
                live,
                scene.as_ref().map(|s| s.lock()).as_deref(),
            )));
            *last = Some(snap);
        }
        RuntimeEvent::Overlay(scene) => {
            *overlay.lock() = Some(scene.clone());
            if let Some(snap) = last.lock().as_ref() {
                emit(WorkerEvent::Preview(preview(
                    snap,
                    live,
                    Some(&scene.lock()),
                )));
            }
        }
        RuntimeEvent::Action(summary, ms) => emit(WorkerEvent::Log(log_entry(
            LogLevel::Action,
            format!("{ms:.0} ms · {summary}"),
        ))),
        RuntimeEvent::Step(i, ms, stats) => {
            emit(WorkerEvent::SafetyStats(stats));
            emit(WorkerEvent::Log(log_entry(
                LogLevel::Info,
                format!("Step {i} · {ms:.0} ms"),
            )));
        }
        RuntimeEvent::Confirm(title, description, command_summary, tx) => {
            *waiter.lock() = Some(tx);
            emit(WorkerEvent::Log(log_entry(LogLevel::Safety, title.clone())));
            emit(WorkerEvent::ConfirmPrompt(Some(PendingConfirmRequest {
                title,
                description,
                command_summary,
            })));
        }
        RuntimeEvent::Observation(s) => emit(WorkerEvent::Log(log_entry(LogLevel::Info, s))),
        RuntimeEvent::Paused(reason, tx) => {
            *waiter.lock() = Some(tx);
            let text = status_text(reason).to_string();
            emit(WorkerEvent::ConfirmPrompt(None));
            emit(WorkerEvent::Paused(Some(text.clone())));
            emit(WorkerEvent::Log(log_entry(LogLevel::Safety, text)));
        }
        RuntimeEvent::Resumed => {
            emit(WorkerEvent::Paused(None));
            emit(WorkerEvent::Log(log_entry(
                LogLevel::Info,
                "继续任务，正在重新观察当前窗口",
            )));
        }
        RuntimeEvent::Reviewed => emit(WorkerEvent::ConfirmPrompt(None)),
    })
}

async fn ping_provider(profile: &ProviderProfile) -> anyhow::Result<String> {
    let spec = profile.to_provider_spec()?;
    let env = load_env_credentials();
    let provider: Box<dyn ModelProvider> = build_provider_with_options(
        &spec,
        &env,
        Some(profile.api_key.as_str()),
        Some(profile.proxy_url.as_str()),
    )?;

    let mut input = ModelTurnInput::from_prompt("Reply with a single line: stop");
    let vision = spec.vendor == skydive_providers::ProviderVendor::DeepSeek
        && provider.supports_streaming_vision();
    if vision {
        // Never expose the user's desktop from the connection test.
        input.frame = Some((*Camera::new(false, 75)?.grab(false)?.image).clone());
    }
    input.reasoning_effort = ReasoningEffort::Low;
    let mut stream = provider.stream_turn(input).await?;
    let mut saw = false;
    let mut done = false;
    while let Some(item) = stream.next().await {
        match item? {
            ModelStreamEvent::TextDelta(t) if !vision && !t.trim().is_empty() => saw = true,
            ModelStreamEvent::Command(c) if c.op == skydive_protocol::CommandOp::Ready => {
                saw = true
            }
            ModelStreamEvent::Done { .. } => {
                done = true;
                break;
            }
            _ => {}
        }
    }
    anyhow::ensure!(done && saw, "模型没有返回可用的响应");
    Ok(format!(
        "{} · {}",
        spec.model,
        if vision {
            "合成图与流式指令已接通"
        } else {
            "响应正常"
        }
    ))
}

async fn run_agent_task(
    req: RunAgentRequest,
    cancel: watch::Sender<bool>,
    pause: watch::Sender<Option<&'static str>>,
    waiter: Waiter,
    emit: impl Fn(WorkerEvent) + Send + Sync + Clone + 'static,
) -> anyhow::Result<()> {
    let spec = req.profile.to_provider_spec()?;
    let provider = build_provider_with_options(
        &spec,
        &load_env_credentials(),
        Some(&req.profile.api_key),
        Some(&req.profile.proxy_url),
    )?;
    let mut rt = SkydiveRuntime::with_provider(
        RuntimeOptions {
            provider_spec: spec.to_string(),
            live: req.live,
            cursor_preset: req.cursor_preset,
            sleep_mode: req.sleep_mode,
            reasoning_effort: req.reasoning_effort,
            jpeg_quality: req.jpeg_quality,
            custom_instructions: Some(req.custom_instructions),
            db_path: None,
        },
        provider.into(),
    )?;
    rt.cancel = cancel;
    rt.pause = pause;
    rt.inspect_hd = req.inspect_hd;
    rt.voice = req.voice;
    rt.target_window = req.target_window;
    rt.capture_desktop |= req.observe_only;
    rt.notify = Some(runtime_events(rt.capture_desktop, waiter, emit.clone()));
    emit(WorkerEvent::Log(log_entry(
        LogLevel::Info,
        format!(
            "{} · {}",
            spec.model,
            if spec.is_realtime() {
                "Duplex · connecting"
            } else {
                "Streaming"
            }
        ),
    )));
    let report = rt
        .run_agent_loop(
            &req.goal,
            req.max_steps,
            req.step_delay_ms,
            req.show_overlay,
        )
        .await?;
    let summary = status_text(&report.stop_reason);
    let level = match report.stop_reason.as_str() {
        "verified_complete" | "verified_input" | "local_action_completed" | "model_completed" => {
            LogLevel::Success
        }
        "failed" | "blocked_by_safety_gate" | "goal_echo_blocked" => LogLevel::Error,
        _ => LogLevel::Safety,
    };
    let active = (report.total_elapsed_ms - report.paused_ms).max(0.) / 1000.;
    let progress = if report.steps_completed == 0 && report.observations > 0 {
        format!("观察 {} 次，未完成首步", report.observations)
    } else {
        format!("完成 {} 步", report.steps_completed)
    };
    let paused = if report.paused_ms >= 100. {
        format!(" · 暂停 {:.1}s", report.paused_ms / 1000.)
    } else {
        String::new()
    };
    emit(WorkerEvent::Log(log_entry(
        LogLevel::Info,
        format!(
            "采集 {} 帧 · 发送 {} 帧",
            report.frames_captured, report.frames_sent
        ),
    )));
    emit(WorkerEvent::Log(log_entry(
        level,
        format!("{summary} · {progress} · 活动 {active:.1}s{paused}"),
    )));
    Ok(())
}

fn status_text(reason: &str) -> &str {
    match reason {
        "drag_takeover" | "keyboard_takeover" | "click_takeover" => {
            "你已接管 · 点继续后等待鼠标停稳，再重新观察"
        }
        "manual_pause" => "已暂停 · 等待继续",
        "needs_user" | "sensitive_screen" => "请手动完成登录或验证 · 画面发送已暂停",
        "wrong_window" => "请切回指定窗口后继续 · 已暂停画面发送",
        "capture_failed" => "桌面采集失败 · 已停止，请检查窗口和屏幕权限",
        "focus_changed" => "前台窗口或焦点已变化 · 切回目标窗口再继续",
        "target_changed" => "点击目标已变化 · 等页面稳定后再继续",
        "focus_required" => "请将光标放入目标输入框，再继续",
        "address_unavailable" => "地址栏未获得焦点 · 请在浏览器按 Ctrl+L 后继续",
        "field_not_empty" => "字段已有内容 · 请核对或清空后继续",
        "address_target_mismatch" => "请确认输入框，当前焦点在地址栏",
        "invalid_target" => "目标不可用，请切回目标窗口",
        "input_mismatch" => "输入结果未匹配 · 请核对当前字段",
        "submitted_unverified" => "已提交，结果尚未核实 · 不会重复提交",
        "stopped_unverified" => "已停止 · 未核实任务结果",
        "reported_complete" => "模型报告完成 · 未独立核实",
        "verified_complete" => "已核实仓库地址和公开状态",
        "verified_input" => "输入结果已回读确认",
        "local_action_completed" => "本地操作已执行",
        "model_completed" => "模拟任务已结束",
        "cancelled" => "已停止 · 已释放按键和鼠标",
        "no_progress" => "界面未取得进展 · 已停止重复操作",
        "replay_prevented" => "已拦截恢复后的重复动作 · 请核对界面",
        "step_limit" => "已达步数上限 · 任务未核实",
        "goal_echo_blocked" => "已阻止将任务原文输入应用",
        "outside_screen" => "目标坐标在主屏之外",
        "failed" => "模型报告任务失败",
        "blocked_by_safety_gate" => "安全检查未通过",
        other => other,
    }
}

pub fn collect_doctor_snapshot() -> DoctorSnapshot {
    let dxgi_status = match DxgiCapturer::new() {
        Ok(c) => format!("OK ({} display(s))", c.list_displays().len()),
        Err(e) => format!("Unavailable ({e})"),
    };
    let gdi_status = match GdiCapturer::new() {
        Ok(c) => format!("OK ({} display(s))", c.list_displays().len()),
        Err(e) => format!("Unavailable ({e})"),
    };
    let audio_status = "Mic off by default · Gemini Live 16 kHz in / 24 kHz out".into();
    let proxy = detect_windows_proxy_tun_conflict(&ProxyConfig::default());
    let trials_ok = parse_field_trials(SKYDIVE_WEBRTC_FIELD_TRIALS).is_ok();
    let codex_oauth_found = default_codex_auth_path()
        .map(|p| p.exists())
        .unwrap_or(false);
    let env = load_env_credentials();
    let env_keys_summary = format!(
        "GEMINI={}, OPENAI={}, OPENROUTER={}, DEEPSEEK={}, OLLAMA_URL={}",
        env.gemini_api_key.is_some(),
        env.openai_api_key.is_some(),
        env.openrouter_api_key.is_some(),
        env.deepseek_api_key.is_some(),
        env.ollama_base_url.is_some()
    );

    DoctorSnapshot {
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        dxgi_status,
        gdi_status,
        audio_status,
        proxy_conflict: proxy.has_conflict,
        proxy_warnings: proxy.warnings,
        field_trials_ok: trials_ok,
        codex_oauth_found,
        env_keys_summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn approve_and_cancel_reach_waiting_worker() {
        for decision in [true, false] {
            let mut worker = AgentWorker::spawn(None);
            let profile = ProviderProfile::default_presets()
                .into_iter()
                .find(|p| p.vendor == skydive_providers::ProviderVendor::Mock)
                .unwrap();
            worker.send(WorkerCmd::RunAgent(RunAgentRequest {
                profile,
                goal: "delete all my files permanently".into(),
                target_window: String::new(),
                live: false,
                observe_only: false,
                voice: false,
                show_overlay: false,
                inspect_hd: false,
                max_steps: 2,
                step_delay_ms: 0,
                cursor_preset: CursorSpeedPreset::Fast,
                sleep_mode: SleepMode::Relative,
                reasoning_effort: ReasoningEffort::Low,
                jpeg_quality: 70,
                custom_instructions: String::new(),
            }));
            let deadline = Instant::now() + std::time::Duration::from_secs(8);
            let mut prompted = false;
            let mut done = false;
            let mut success = false;
            while Instant::now() < deadline && !done {
                for event in worker.poll_events() {
                    match event {
                        WorkerEvent::ConfirmPrompt(Some(_)) => {
                            prompted = true;
                            worker.send(WorkerCmd::ConfirmDecision(decision));
                        }
                        WorkerEvent::BusyChanged(false) => done = true,
                        WorkerEvent::Log(entry) if matches!(entry.level, LogLevel::Success) => {
                            success = true
                        }
                        _ => {}
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert!(prompted && done);
            assert_eq!(success, decision);
        }
    }
}
