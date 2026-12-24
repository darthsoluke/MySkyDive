use std::path::PathBuf;
use std::time::Instant;

use eframe::egui;
use egui::{
    Align, Color32, ColorImage, CornerRadius, Frame, Layout, Margin, ResizeDirection, RichText,
    Sense, Stroke, TextureHandle, TextureOptions, Vec2, ViewportCommand, WindowLevel,
};
use skydive_protocol::{CursorSpeedPreset, ReasoningEffort, SleepMode};
use skydive_providers::ProviderVendor;
use skydive_safety_storage::SafetyAuditStats;

use crate::config::{GuiConfig, ProviderProfile, ALL_VENDORS};
use crate::glass::{
    circle_action_button, fluid_orb, glass_capsule, glass_card, glass_chip, glass_field_row_width,
    glass_icon_pill, paint_atmospheric_backdrop, paint_status_dot, paint_top_specular,
    segmented_pill, with_alpha, GlassPalette, OrbMode, VectorIcon,
};
use crate::worker::{
    AgentWorker, DoctorSnapshot, LogEntry, LogLevel, PendingConfirmRequest, PreviewFrame,
    RunAgentRequest, WorkerCmd, WorkerEvent,
};

/// Progressive disclosure: at most ONE collapsible glass drawer is open at any moment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Drawer {
    None,
    Providers,
    Viewport,
    Tuning,
    Activity,
}

const REASONING_LEVELS: &[ReasoningEffort] = &[
    ReasoningEffort::None,
    ReasoningEffort::XLow,
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::XHigh,
    ReasoningEffort::TwoXHigh,
    ReasoningEffort::ThreeXHigh,
    ReasoningEffort::Max,
];

pub struct MySkyDiveApp {
    config: GuiConfig,
    config_path: PathBuf,
    worker: AgentWorker,
    drawer: Drawer,
    goal_input: String,
    target_window: String,
    multi_step: bool,
    voice: bool,
    observe_only: bool,
    started: Option<Instant>,
    paused_at: Option<Instant>,
    pinned_on_top: bool,
    compact_bar: bool,
    show_api_key: bool,
    show_services_accordion: bool,
    busy: bool,
    paused: Option<String>,
    logs: Vec<LogEntry>,
    show_log_status: bool,
    preview_meta: Option<PreviewFrame>,
    preview_tex: Option<TextureHandle>,
    ping_status: Option<(bool, f64, String)>,
    safety_stats: SafetyAuditStats,
    pending_confirm: Option<PendingConfirmRequest>,
    doctor: Option<DoctorSnapshot>,
    gateway_url: Option<String>,
    mcp_url: Option<String>,
    toast: Option<(String, bool, Instant)>,
    last_esc_press: Option<Instant>,
    new_vendor_choice: ProviderVendor,
}

impl MySkyDiveApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_drawer: Drawer) -> anyhow::Result<Self> {
        install_cjk_fallback_fonts(&cc.egui_ctx);
        let (mut config, config_path) = GuiConfig::load_or_default()?;
        if !cfg!(windows) {
            config.live_mode = false;
        }
        if std::env::args().any(|arg| arg == "--deepseek") {
            let profile = config
                .deepseek()
                .ok_or_else(|| anyhow::anyhow!("missing official DeepSeek Flash profile"))?;
            config.active_profile_id = profile.id.clone();
            config.live_mode = false;
            config.step_delay_ms = 0;
        } else if std::env::args().any(|arg| arg == "--duplex") {
            if let Some(p) = config.profiles.iter().find(|p| p.id == "gemini-4-live") {
                config.active_profile_id = p.id.clone();
            }
            config.step_delay_ms = 0;
            config.live_mode = false;
        }
        GlassPalette::for_theme(config.dark_mode).apply_to_egui(&cc.egui_ctx);

        let worker = AgentWorker::spawn(Some(cc.egui_ctx.clone()));
        worker.send(WorkerCmd::RunDoctor);
        worker.send(WorkerCmd::CapturePreview {
            live: config.live_mode,
            inspect_hd: config.inspect_hd_preview,
            jpeg_quality: config.jpeg_quality,
        });

        Ok(Self {
            config,
            config_path,
            worker,
            drawer: initial_drawer,
            goal_input: String::new(),
            target_window: String::new(),
            multi_step: true,
            voice: false,
            observe_only: false,
            started: None,
            paused_at: None,
            pinned_on_top: true,
            compact_bar: initial_drawer == Drawer::None,
            show_api_key: false,
            show_services_accordion: false,
            busy: false,
            paused: None,
            logs: Vec::new(),
            show_log_status: false,
            preview_meta: None,
            preview_tex: None,
            ping_status: None,
            safety_stats: SafetyAuditStats::default(),
            pending_confirm: None,
            doctor: None,
            gateway_url: None,
            mcp_url: None,
            toast: None,
            last_esc_press: None,
            new_vendor_choice: ProviderVendor::DeepSeek,
        })
    }

    fn sync_window_height(&self, ctx: &egui::Context) {
        let target = if self.pending_confirm.is_some() {
            Vec2::new(760.0, 306.0)
        } else {
            match self.drawer {
                Drawer::None => Vec2::new(740.0, 180.0),
                Drawer::Providers => Vec2::new(820.0, 592.0),
                Drawer::Viewport => Vec2::new(780.0, 534.0),
                Drawer::Tuning => Vec2::new(740.0, 604.0),
                Drawer::Activity => Vec2::new(760.0, 462.0),
            }
        };
        ctx.send_viewport_cmd(ViewportCommand::InnerSize(target));
    }

    fn toggle_drawer(&mut self, target: Drawer, ctx: &egui::Context) {
        if self.drawer == target {
            self.drawer = Drawer::None;
            self.compact_bar = true;
        } else {
            self.drawer = target;
            self.compact_bar = false;
            if target == Drawer::Viewport && !self.busy {
                self.worker.send(WorkerCmd::CapturePreview {
                    live: self.config.live_mode || self.observe_only,
                    inspect_hd: self.config.inspect_hd_preview,
                    jpeg_quality: self.config.jpeg_quality,
                });
            } else if target == Drawer::Activity && self.doctor.is_none() {
                self.worker.send(WorkerCmd::RunDoctor);
            }
        }
        self.sync_window_height(ctx);
    }

    fn toggle_compact_bar(&mut self, ctx: &egui::Context) {
        if self.drawer != Drawer::None {
            self.drawer = Drawer::None;
            self.compact_bar = true;
        } else {
            self.drawer = Drawer::Providers;
            self.compact_bar = false;
        }
        self.sync_window_height(ctx);
    }

    fn toggle_pin(&mut self, ctx: &egui::Context) {
        self.pinned_on_top = !self.pinned_on_top;
        ctx.send_viewport_cmd(ViewportCommand::WindowLevel(if self.pinned_on_top {
            WindowLevel::AlwaysOnTop
        } else {
            WindowLevel::Normal
        }));
    }

    fn show_toast(&mut self, msg: impl Into<String>, ok: bool) {
        self.toast = Some((msg.into(), ok, Instant::now()));
    }

    fn save_config(&mut self) {
        match self.config.save() {
            Ok(path) => {
                self.config_path = path;
                self.show_toast("Saved", true);
            }
            Err(e) => self.show_toast(format!("{e}"), false),
        }
    }

    fn orb_mode(&self) -> OrbMode {
        if self.pending_confirm.is_some() || self.paused.is_some() {
            OrbMode::Confirm
        } else if self.busy {
            OrbMode::Working
        } else if self.show_log_status
            && matches!(self.logs.last().map(|l| &l.level), Some(LogLevel::Error))
        {
            OrbMode::Error
        } else if self.config.live_mode {
            OrbMode::LiveIdle
        } else {
            OrbMode::Idle
        }
    }

    fn drain_worker_events(&mut self, ctx: &egui::Context) {
        for ev in self.worker.poll_events() {
            match ev {
                WorkerEvent::Log(entry) => {
                    self.show_log_status = true;
                    self.logs.push(entry);
                    if self.logs.len() > 300 {
                        self.logs.drain(0..80);
                    }
                }
                WorkerEvent::Preview(frame) => {
                    if self.paused.is_some() {
                        continue;
                    }
                    let color_img = ColorImage::from_rgba_unmultiplied(
                        [frame.width as usize, frame.height as usize],
                        &frame.rgba,
                    );
                    if let Some(tex) = &mut self.preview_tex {
                        tex.set(color_img, TextureOptions::LINEAR);
                    } else {
                        self.preview_tex = Some(ctx.load_texture(
                            "screen-preview",
                            color_img,
                            TextureOptions::LINEAR,
                        ));
                    }
                    self.preview_meta = Some(frame);
                }
                WorkerEvent::Paused(reason) => {
                    if reason.is_some() {
                        self.paused_at.get_or_insert_with(Instant::now);
                    } else if let (Some(start), Some(paused)) =
                        (&mut self.started, self.paused_at.take())
                    {
                        *start += paused.elapsed();
                    }
                    self.paused = reason;
                    self.preview_meta = None;
                    self.preview_tex = None;
                }
                WorkerEvent::BusyChanged(b) => {
                    self.busy = b;
                    if !b {
                        self.started = None;
                        self.paused_at = None;
                        self.paused = None;
                    }
                }
                WorkerEvent::PingResult {
                    ok,
                    latency_ms,
                    detail,
                } => {
                    self.ping_status = Some((ok, latency_ms, detail));
                }
                WorkerEvent::SafetyStats(s) => self.safety_stats = s,
                WorkerEvent::ConfirmPrompt(req) => {
                    let changed = self.pending_confirm.is_some() != req.is_some();
                    self.pending_confirm = req;
                    if changed {
                        self.sync_window_height(ctx);
                    }
                }
                WorkerEvent::Doctor(d) => self.doctor = Some(d),
                WorkerEvent::GatewayStatus(u) => self.gateway_url = u,
                WorkerEvent::McpStatus(u) => self.mcp_url = u,
            }
        }

        if let Some((_, _, at)) = &self.toast {
            if at.elapsed().as_secs_f32() > 3.0 {
                self.toast = None;
            }
        }
    }

    fn trigger_run(&mut self) {
        if self.busy || self.goal_input.trim().is_empty() {
            return;
        }
        let steps = if self.multi_step {
            self.config.max_steps
        } else {
            1
        };
        self.show_api_key = false;
        let req = RunAgentRequest {
            profile: self.config.for_connection(self.config.active_profile()),
            goal: self.goal_input.trim().to_string(),
            target_window: self.target_window.trim().to_owned(),
            observe_only: self.observe_only,
            voice: self.voice && self.config.active_profile().vendor == ProviderVendor::GeminiLive,
            live: self.config.live_mode,
            show_overlay: self.config.show_overlay,
            inspect_hd: self.config.inspect_hd_preview,
            max_steps: steps,
            step_delay_ms: self.config.step_delay_ms,
            cursor_preset: self.config.cursor_preset,
            sleep_mode: self.config.sleep_mode,
            reasoning_effort: self.config.reasoning_effort,
            jpeg_quality: self.config.jpeg_quality,
            custom_instructions: self.config.custom_instructions.clone(),
        };
        if self.mcp_url.is_some() {
            self.show_toast("请先停止 MCP 服务，再启动桌面任务", false);
            return;
        }
        self.started = Some(Instant::now());
        self.busy = true;
        self.worker.send(WorkerCmd::RunAgent(req));
    }

    fn render_top_floating_bar(&mut self, ui: &mut egui::Ui, pal: &GlassPalette) {
        let ctx = ui.ctx().clone();
        // Top 10px edge + empty center space in top bar drag the frameless glass window
        // (never overlaps buttons or pills)
        let top_edge = egui::Rect::from_min_size(
            egui::Pos2::new(ui.max_rect().left() + 64.0, ui.max_rect().top()),
            Vec2::new((ui.max_rect().width() - 128.0).max(40.0), 12.0),
        );
        if ui
            .interact(
                top_edge,
                ui.scope_id().with("glass_top_edge_drag"),
                Sense::drag(),
            )
            .drag_started()
        {
            ctx.send_viewport_cmd(ViewportCommand::StartDrag);
        }

        let _bar_resp = ui.allocate_ui_with_layout(
            Vec2::new(ui.available_width(), 32.0),
            Layout::left_to_right(Align::Center),
            |ui| {
                // macOS-style minimal window controls (close / minimize / expand)
                ui.spacing_mut().item_spacing.x = 6.0;
                for (color, tip, action) in [
                    (pal.accent_coral, "Close", 0u8),
                    (pal.accent_amber, "Minimize", 1u8),
                    (pal.accent_emerald, "Expand / Collapse", 2u8),
                ] {
                    let (dot_rect, dot_resp) =
                        ui.allocate_exact_size(Vec2::splat(13.0), Sense::click());
                    let fill = if dot_resp.hovered() {
                        color
                    } else {
                        with_alpha(color, 195)
                    };
                    ui.painter().circle_filled(dot_rect.center(), 5.5, fill);
                    if dot_resp.on_hover_text(tip).clicked() {
                        match action {
                            0 => ctx.send_viewport_cmd(ViewportCommand::Close),
                            1 => ctx.send_viewport_cmd(ViewportCommand::Minimized(true)),
                            _ => self.toggle_compact_bar(&ctx),
                        }
                    }
                }
                ui.add_space(6.0);

                // Left: Clickable Provider Capsule (layout explains: click to switch/configure model)
                let active = self.config.active_profile();
                let cred_ok = self
                    .config
                    .for_connection(active)
                    .has_effective_credential();
                let short_name = if active.vendor == ProviderVendor::DeepSeek
                    && active.model == "deepseek-flash"
                {
                    "V4.1 Flash 1214".to_owned()
                } else {
                    active.model.clone()
                };
                let vendor_tag = if self.voice && active.vendor == ProviderVendor::GeminiLive {
                    "Duplex + Mic"
                } else if active.vendor.is_realtime() {
                    "Duplex"
                } else {
                    active.vendor.as_str()
                };
                let provider_open = self.drawer == Drawer::Providers;

                let pill_resp = Frame::NONE
                    .fill(if provider_open {
                        with_alpha(pal.accent_blue, if pal.dark { 58 } else { 32 })
                    } else {
                        pal.surface
                    })
                    .stroke(Stroke::new(
                        1.0,
                        if provider_open {
                            with_alpha(pal.accent_blue, 170)
                        } else {
                            pal.rim_subtle
                        },
                    ))
                    .corner_radius(CornerRadius::same(255))
                    .inner_margin(Margin::symmetric(10, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            paint_status_dot(
                                ui,
                                if cred_ok {
                                    pal.accent_emerald
                                } else {
                                    pal.accent_amber
                                },
                                8.0,
                            );
                            ui.label(
                                RichText::new(&short_name)
                                    .size(12.5)
                                    .strong()
                                    .color(pal.text_primary),
                            );
                            ui.label(
                                RichText::new(vendor_tag)
                                    .size(11.0)
                                    .color(pal.text_tertiary),
                            );
                            ui.label(
                                RichText::new(if provider_open { "▴" } else { "▾" })
                                    .size(10.0)
                                    .color(pal.text_secondary),
                            );
                        });
                    })
                    .response
                    .interact(egui::Sense::click())
                    .on_hover_text(if cred_ok {
                        "切换或编辑模型供应商"
                    } else {
                        "点击填写 API Key / 选择模型"
                    });
                if pill_resp.clicked() {
                    self.toggle_drawer(Drawer::Providers, &ctx);
                }

                let mut mode = if self.config.live_mode {
                    2
                } else if self.observe_only {
                    1
                } else {
                    0
                };
                if segmented_pill(
                    ui,
                    pal,
                    &mut mode,
                    &[
                        (0, "Dry-Run", Some(pal.accent_blue)),
                        (1, "Observe", Some(pal.accent_violet)),
                        (2, "Live", Some(pal.accent_coral)),
                    ],
                ) {
                    if !cfg!(windows) && mode != 0 {
                        self.show_toast("桌面采集与控制仅支持 Windows。请从设置面板打开 Wet Lab 操作仿真机器人。", false);
                        return;
                    }
                    if self.busy || self.mcp_url.is_some() {
                        self.show_toast("请先停止当前任务或 MCP 服务", false);
                        return;
                    }
                    self.show_log_status = false;
                    self.config.live_mode = mode == 2;
                    self.observe_only = mode == 1;
                    self.worker.send(WorkerCmd::CapturePreview {
                        live: self.config.live_mode || self.observe_only,
                        inspect_hd: self.config.inspect_hd_preview,
                        jpeg_quality: self.config.jpeg_quality,
                    });
                }

                // Right: 5 crisp SF-style vector pills (Hick's Law: minimal cognitive load)
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;

                    if glass_icon_pill(
                        ui,
                        pal,
                        VectorIcon::Pin,
                        self.pinned_on_top,
                        Some(pal.accent_violet),
                    )
                    .on_hover_text("窗口置顶")
                    .clicked()
                    {
                        self.toggle_pin(&ctx);
                    }

                    if glass_icon_pill(
                        ui,
                        pal,
                        VectorIcon::Layers,
                        self.config.show_overlay,
                        Some(pal.accent_blue),
                    )
                    .on_hover_text("屏上穿透标注")
                    .clicked()
                    {
                        self.config.show_overlay = !self.config.show_overlay;
                    }

                    if glass_icon_pill(
                        ui,
                        pal,
                        VectorIcon::Activity,
                        self.drawer == Drawer::Activity,
                        Some(pal.accent_blue),
                    )
                    .on_hover_text("时间线 · 体检 · 本地服务")
                    .clicked()
                    {
                        self.toggle_drawer(Drawer::Activity, &ctx);
                    }

                    if glass_icon_pill(
                        ui,
                        pal,
                        VectorIcon::Sliders,
                        self.drawer == Drawer::Tuning,
                        Some(pal.accent_blue),
                    )
                    .on_hover_text("执行参数 · 安全 · 主题")
                    .clicked()
                    {
                        self.toggle_drawer(Drawer::Tuning, &ctx);
                    }

                    if glass_icon_pill(
                        ui,
                        pal,
                        VectorIcon::Eye,
                        self.drawer == Drawer::Viewport,
                        Some(pal.accent_blue),
                    )
                    .on_hover_text("实时视觉预览")
                    .clicked()
                    {
                        self.toggle_drawer(Drawer::Viewport, &ctx);
                    }

                    // Remaining empty middle strip acts as a smooth native drag handle
                    let rem_w = ui.available_width().max(8.0);
                    let (_, spacer_resp) =
                        ui.allocate_exact_size(Vec2::new(rem_w, 28.0), Sense::drag());
                    if spacer_resp.drag_started() {
                        ctx.send_viewport_cmd(ViewportCommand::StartDrag);
                    }
                });
            },
        );
    }

    fn render_command_capsule(&mut self, ui: &mut egui::Ui, pal: &GlassPalette) {
        let mode = self.orb_mode();
        let accent_rim = match mode {
            OrbMode::Working => Some(pal.accent_violet),
            OrbMode::Confirm => Some(pal.accent_amber),
            OrbMode::LiveIdle => Some(pal.accent_coral),
            _ => None,
        };

        let capsule_resp = glass_capsule(pal, accent_rim).show(ui, |ui| {
            ui.allocate_ui_with_layout(
                Vec2::new(ui.available_width(), 38.0),
                Layout::left_to_right(Align::Center),
                |ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;

                    // Living Fluid Glass Orb (state without words)
                    fluid_orb(ui, 34.0, mode, pal).on_hover_text(match mode {
                        OrbMode::Idle => "就绪 (Dry-Run)",
                        OrbMode::LiveIdle => "就绪 (LIVE 桌面操控)",
                        OrbMode::Working => "执行中 · 双击 Esc 急停",
                        OrbMode::Confirm => "等待本地安全确认",
                        OrbMode::Error => "上一轮出现错误",
                    });

                    // Center borderless Spotlight-style input — vertically centered with orb & send button
                    let send_width = 102.0;
                    let input_w = (ui.available_width() - send_width).max(160.0);
                    let enter_pressed =
                        ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);

                    let text_resp = ui.add_sized(
                        [input_w, 22.0],
                        egui::TextEdit::singleline(&mut self.goal_input)
                            .interactive(!self.busy)
                            .frame(Frame::NONE)
                            .font(egui::FontId::proportional(15.0))
                            .hint_text(
                                RichText::new(if self.config.live_mode {
                                    "Tell Skydive what to do..."
                                } else if self.observe_only {
                                    "查看真实屏幕，模拟键鼠操作…"
                                } else {
                                    "使用模拟画面试运行…"
                                })
                                .color(pal.text_tertiary),
                            ),
                    );
                    if enter_pressed && text_resp.lost_focus() && !self.busy {
                        self.trigger_run();
                    }

                    // Right: Step-mode mini toggle + Fitts's Law Circular Primary Action Button
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if self.busy {
                            if circle_action_button(ui, 36.0, pal.accent_coral, true, true)
                                .on_hover_text("停止 (双击 Esc)")
                                .clicked()
                            {
                                self.worker.emergency_stop();
                            }
                        } else {
                            let ready = !self.goal_input.trim().is_empty();
                            let btn_color = if self.config.live_mode {
                                pal.accent_coral
                            } else {
                                pal.accent_blue
                            };
                            if circle_action_button(ui, 36.0, btn_color, false, ready)
                                .on_hover_text("运行 (Enter)")
                                .clicked()
                            {
                                self.trigger_run();
                            }
                        }

                        if self.started.is_some() && self.pending_confirm.is_none() {
                            if self.paused.is_some() {
                                if glass_chip(ui, pal, "继续", true, Some(pal.accent_emerald))
                                    .clicked()
                                {
                                    self.worker.send(WorkerCmd::ConfirmDecision(true));
                                }
                            } else if glass_chip(ui, pal, "暂停", false, Some(pal.accent_amber))
                                .clicked()
                            {
                                self.worker.pause();
                            }
                            return;
                        }
                        let step_label = if self.multi_step {
                            format!("{}×", self.config.max_steps)
                        } else {
                            "1×".into()
                        };
                        if glass_chip(ui, pal, &step_label, self.multi_step, Some(pal.accent_blue))
                            .on_hover_text(if self.multi_step {
                                "多步循环（点此切为 1× 单步）"
                            } else {
                                "单步（点此切为多步循环）"
                            })
                            .clicked()
                        {
                            self.multi_step = !self.multi_step;
                        }
                    });
                },
            );
        });

        paint_top_specular(ui, capsule_resp.response.rect, pal, 24.0);

        {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if let Some(started) = self.started {
                    let elapsed = self
                        .paused_at
                        .unwrap_or_else(Instant::now)
                        .saturating_duration_since(started);
                    ui.monospace(format!("{:.1}s", elapsed.as_secs_f64()));
                    if let Some(meta) = &self.preview_meta {
                        ui.label(
                            RichText::new(format!(
                                "{}×{} · {:.0} ms",
                                meta.width, meta.height, meta.capture_ms
                            ))
                            .size(11.5)
                            .color(pal.text_secondary),
                        );
                    }
                    ui.separator();
                }
                if let Some(why) = &self.paused {
                    paint_status_dot(ui, pal.accent_amber, 6.);
                    ui.label(RichText::new(why).size(12.).color(pal.accent_amber));
                } else if let Some((msg, ok, _)) = &self.toast {
                    paint_status_dot(
                        ui,
                        if *ok {
                            pal.accent_emerald
                        } else {
                            pal.accent_coral
                        },
                        6.0,
                    );
                    ui.label(RichText::new(msg).size(11.5).color(pal.text_secondary));
                } else if let Some(last) = self.logs.last().filter(|_| self.show_log_status) {
                    let col = match last.level {
                        LogLevel::Action => pal.accent_blue,
                        LogLevel::Safety => pal.accent_amber,
                        LogLevel::Success => pal.accent_emerald,
                        LogLevel::Error => pal.accent_coral,
                        LogLevel::Info => pal.text_tertiary,
                    };
                    paint_status_dot(ui, col, 6.0);
                    let truncated: String = last.message.chars().take(64).collect();
                    if ui
                        .add(
                            egui::Label::new(
                                RichText::new(truncated)
                                    .size(11.5)
                                    .color(pal.text_secondary),
                            )
                            .sense(egui::Sense::click()),
                        )
                        .on_hover_text("展开时间线")
                        .clicked()
                    {
                        let ctx = ui.ctx().clone();
                        self.toggle_drawer(Drawer::Activity, &ctx);
                    }
                } else {
                    let hint = if self.config.live_mode {
                        "真实桌面 · 键鼠已启用 · 点击或滚轮接管 · 双击 Esc 停止"
                    } else if self.observe_only {
                        "主屏画面会发送给所选模型 · 不操作键鼠"
                    } else {
                        "模拟画面与键鼠 · 选择 Observe 查看主屏，选择 Live 执行操作"
                    };
                    ui.label(RichText::new(hint).size(11.5).color(pal.text_secondary));
                }
            });
        }
    }

    fn render_confirm_sheet(&mut self, ui: &mut egui::Ui, pal: &GlassPalette) {
        let Some(req) = self.pending_confirm.clone() else {
            return;
        };
        ui.add_space(6.0);
        let resp = Frame::NONE
            .fill(with_alpha(pal.accent_amber, if pal.dark { 36 } else { 28 }))
            .stroke(Stroke::new(1.2, with_alpha(pal.accent_amber, 190)))
            .corner_radius(CornerRadius::same(18))
            .inner_margin(Margin::symmetric(16, 12))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new(&req.title)
                                .size(14.0)
                                .strong()
                                .color(pal.text_primary),
                        );
                        ui.label(
                            RichText::new(&req.description)
                                .size(11.5)
                                .color(pal.text_secondary),
                        );
                        ui.label(
                            RichText::new(&req.command_summary)
                                .monospace()
                                .size(11.0)
                                .color(pal.text_tertiary),
                        );
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let approve = egui::Button::new(
                            RichText::new("Approve")
                                .size(12.5)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(pal.accent_emerald)
                        .corner_radius(CornerRadius::same(255))
                        .min_size(Vec2::new(82.0, 30.0));
                        if ui.add(approve).clicked() {
                            self.worker.send(WorkerCmd::ConfirmDecision(true));
                        }
                        if glass_chip(ui, pal, "Cancel", false, None).clicked() {
                            self.worker.send(WorkerCmd::ConfirmDecision(false));
                        }
                    });
                });
            });
        paint_top_specular(ui, resp.response.rect, pal, 18.0);
    }

    fn render_providers_drawer(&mut self, ui: &mut egui::Ui, pal: &GlassPalette) {
        let card = glass_card(pal, 20, 14).show(ui, |ui| {
            let list_w = 228.0;
            let list_h = (ui.available_height() - 42.0).clamp(220.0, 320.0);

            ui.horizontal_top(|ui| {
                // Left column: compact fixed-height provider cards (never stretches vertically)
                ui.vertical(|ui| {
                    ui.set_width(list_w);
                    egui::ScrollArea::vertical()
                        .id_salt("glass_providers_list")
                        .max_height(list_h)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 4.0;
                            let active_id = self.config.active_profile_id.clone();
                            let card_inner_w = list_w - 28.0;
                            for p in &self.config.profiles {
                                let selected = p.id == active_id;
                                let ready =
                                    self.config.for_connection(p).has_effective_credential();
                                let row_resp = Frame::NONE
                                    .fill(if selected {
                                        with_alpha(pal.accent_blue, if pal.dark { 62 } else { 32 })
                                    } else {
                                        Color32::TRANSPARENT
                                    })
                                    .stroke(if selected {
                                        Stroke::new(1.0, with_alpha(pal.accent_blue, 160))
                                    } else {
                                        Stroke::NONE
                                    })
                                    .corner_radius(CornerRadius::same(11))
                                    .inner_margin(Margin::symmetric(8, 5))
                                    .show(ui, |ui| {
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(card_inner_w, 32.0),
                                            Layout::left_to_right(Align::Center),
                                            |ui| {
                                                ui.spacing_mut().item_spacing.x = 7.0;
                                                paint_status_dot(
                                                    ui,
                                                    if ready {
                                                        pal.accent_emerald
                                                    } else {
                                                        pal.accent_amber
                                                    },
                                                    7.0,
                                                );
                                                ui.vertical(|ui| {
                                                    ui.spacing_mut().item_spacing.y = 1.0;
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(&p.label)
                                                                .size(12.0)
                                                                .strong()
                                                                .color(pal.text_primary),
                                                        )
                                                        .truncate(),
                                                    );
                                                    ui.add(
                                                        egui::Label::new(
                                                            RichText::new(format!(
                                                                "{}:{}",
                                                                p.vendor, p.model
                                                            ))
                                                            .size(10.5)
                                                            .color(pal.text_tertiary),
                                                        )
                                                        .truncate(),
                                                    );
                                                });
                                            },
                                        );
                                    })
                                    .response
                                    .interact(egui::Sense::click());
                                if row_resp.clicked() && !self.busy {
                                    self.show_api_key = false;
                                    self.show_log_status = false;
                                    self.config.active_profile_id = p.id.clone();
                                    self.ping_status = None;
                                }
                            }
                        });

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("add_vendor_glass")
                            .width(142.0)
                            .selected_text(self.new_vendor_choice.as_str())
                            .show_ui(ui, |ui| {
                                for &v in ALL_VENDORS {
                                    ui.selectable_value(&mut self.new_vendor_choice, v, v.as_str());
                                }
                            });
                        if glass_chip(ui, pal, "+", false, None)
                            .on_hover_text("新建自定义 Provider")
                            .clicked()
                        {
                            let p = ProviderProfile::new_custom(self.new_vendor_choice);
                            self.config.active_profile_id = p.id.clone();
                            self.config.profiles.push(p);
                        }
                    });
                });

                ui.add_space(12.0);

                // Right column: crisp compact Apple-style form stack (every field 34px tall)
                let right_w = ui.available_width().max(320.0);
                ui.vertical(|ui| {
                    ui.set_width(right_w);
                    ui.spacing_mut().item_spacing.y = 8.0;
                    let can_delete = self.config.profiles.len() > 1;
                    let before = self.config.active_profile().clone();
                    let active_clone = {
                        let p = self.config.active_profile_mut();
                        let env_hint = p.env_var_hint();
                        if p.vendor == ProviderVendor::DeepSeek && p.model == "deepseek-flash" {
                            ui.label(
                                RichText::new(
                                    "V4.1 Flash 1214 · 图片输入 · SSE 流式指令 · 关闭思考",
                                )
                                .size(12.)
                                .color(pal.accent_blue),
                            );
                        }

                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("vendor_edit_glass")
                                .width(120.0)
                                .selected_text(p.vendor.as_str())
                                .show_ui(ui, |ui| {
                                    for &v in ALL_VENDORS {
                                        if ui
                                            .selectable_value(&mut p.vendor, v, v.as_str())
                                            .changed()
                                        {
                                            self.show_api_key = false;
                                            let defaults = ProviderProfile::new_custom(v);
                                            p.api_key.clear();
                                            p.model = defaults.model;
                                            p.label = defaults.label;
                                            p.base_url = defaults.base_url;
                                            p.notes.clear();
                                            self.ping_status = None;
                                        }
                                    }
                                });
                            let rem = ui.available_width().max(160.0);
                            glass_field_row_width(
                                ui,
                                pal,
                                rem,
                                "Display name",
                                &mut p.label,
                                false,
                            );
                        });

                        glass_field_row_width(
                            ui,
                            pal,
                            right_w,
                            "Model ID (e.g. gemini-4-neon)",
                            &mut p.model,
                            false,
                        );
                        glass_field_row_width(
                            ui,
                            pal,
                            right_w,
                            "Base URL (blank = vendor default)",
                            &mut p.base_url,
                            false,
                        );

                        ui.horizontal(|ui| {
                            let eye_w = 52.0;
                            let key_w = (right_w - eye_w - 8.0).max(160.0);
                            glass_field_row_width(
                                ui,
                                pal,
                                key_w,
                                &format!("API Key · {env_hint}"),
                                &mut p.api_key,
                                !self.show_api_key,
                            );
                            if glass_chip(
                                ui,
                                pal,
                                if self.show_api_key { "Hide" } else { "Show" },
                                self.show_api_key,
                                None,
                            )
                            .clicked()
                            {
                                self.show_api_key = !self.show_api_key;
                            }
                        });

                        glass_field_row_width(
                            ui,
                            pal,
                            right_w,
                            "Proxy URL (optional, e.g. http://127.0.0.1:7897)",
                            &mut p.proxy_url,
                            false,
                        );

                        p.clone()
                    };
                    if before != active_clone {
                        self.show_log_status = false;
                        self.ping_status = None;
                    }

                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        let save_btn = egui::Button::new(
                            RichText::new("Save")
                                .size(12.5)
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(pal.accent_blue)
                        .corner_radius(CornerRadius::same(255))
                        .min_size(Vec2::new(68.0, 28.0));
                        if ui.add(save_btn).clicked() {
                            self.save_config();
                        }

                        if ui
                            .add_enabled(
                                !self.busy && self.mcp_url.is_none(),
                                egui::Button::new(RichText::new("Ping").size(12.0))
                                    .fill(pal.surface_elevated)
                                    .stroke(Stroke::new(1.0, pal.rim_subtle))
                                    .corner_radius(CornerRadius::same(255))
                                    .min_size(Vec2::new(58.0, 28.0)),
                            )
                            .clicked()
                        {
                            self.worker.send(WorkerCmd::PingProvider {
                                profile: self.config.for_connection(&active_clone),
                            });
                        }

                        if glass_chip(
                            ui,
                            pal,
                            "Portable",
                            self.config.portable_mode,
                            Some(pal.accent_emerald),
                        )
                        .on_hover_text(format!(
                            "配置保存在: {}",
                            self.config.active_config_path().display()
                        ))
                        .clicked()
                        {
                            self.config.portable_mode = !self.config.portable_mode;
                        }

                        if glass_chip(ui, pal, "Export", false, None)
                            .on_hover_text("复制脱敏 JSON 配置到剪贴板")
                            .clicked()
                        {
                            if let Ok(j) = self.config.export_redacted_json() {
                                ui.ctx().copy_text(j);
                                self.show_toast("Copied redacted JSON", true);
                            }
                        }

                        if can_delete
                            && glass_chip(ui, pal, "Delete", false, Some(pal.accent_coral))
                                .clicked()
                        {
                            let id = self.config.active_profile_id.clone();
                            self.config.profiles.retain(|p| p.id != id);
                            self.config.active_profile_id = self.config.profiles[0].id.clone();
                            self.show_api_key = false;
                            self.ping_status = None;
                        }
                    });

                    if let Some((ok, ms, detail)) = &self.ping_status {
                        ui.horizontal_wrapped(|ui| {
                            paint_status_dot(
                                ui,
                                if *ok {
                                    pal.accent_emerald
                                } else {
                                    pal.accent_coral
                                },
                                7.0,
                            );
                            ui.label(
                                RichText::new(format!("{:.0} ms · {}", ms, detail))
                                    .size(11.5)
                                    .color(if *ok {
                                        pal.accent_emerald
                                    } else {
                                        pal.accent_coral
                                    }),
                            );
                        });
                    }
                });
            });
        });
        paint_top_specular(ui, card.response.rect, pal, 20.0);
    }

    fn render_viewport_drawer(&mut self, ui: &mut egui::Ui, pal: &GlassPalette) {
        let card = glass_card(pal, 20, 12).show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some(meta) = &self.preview_meta {
                    paint_status_dot(
                        ui,
                        if meta.is_live_screen {
                            pal.accent_coral
                        } else {
                            pal.accent_blue
                        },
                        7.0,
                    );
                    ui.label(
                        RichText::new(format!(
                            "{}×{}  ·  {}t  ·  {} KB  ·  {:.1} ms{}",
                            meta.width,
                            meta.height,
                            meta.tiles,
                            meta.jpeg_kb,
                            meta.capture_ms,
                            if meta.is_live_screen {
                                "  ·  GDI"
                            } else {
                                "  ·  SIM"
                            }
                        ))
                        .size(11.5)
                        .color(pal.text_secondary),
                    );
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if glass_chip(ui, pal, "Refresh", false, None).clicked() {
                        self.worker.send(WorkerCmd::CapturePreview {
                            live: self.config.live_mode || self.observe_only,
                            inspect_hd: self.config.inspect_hd_preview,
                            jpeg_quality: self.config.jpeg_quality,
                        });
                    }
                    if segmented_pill(
                        ui,
                        pal,
                        &mut self.config.inspect_hd_preview,
                        &[
                            (false, "768", Some(pal.accent_blue)),
                            (true, "2048 HD", Some(pal.accent_violet)),
                        ],
                    ) {
                        self.worker.send(WorkerCmd::CapturePreview {
                            live: self.config.live_mode || self.observe_only,
                            inspect_hd: self.config.inspect_hd_preview,
                            jpeg_quality: self.config.jpeg_quality,
                        });
                    }
                });
            });
            ui.add_space(6.0);

            if let Some(tex) = &self.preview_tex {
                let size = tex.resolution_vec2();
                let max_w = ui.available_width().max(160.0);
                let max_h = ui.available_height().max(180.0);
                let scale = (max_w / size.x).min(max_h / size.y).min(1.0);
                let draw = Vec2::new(size.x * scale, size.y * scale);
                ui.centered_and_justified(|ui| {
                    ui.image((tex.id(), draw));
                });
            }
        });
        paint_top_specular(ui, card.response.rect, pal, 20.0);
    }

    fn render_tuning_drawer(&mut self, ui: &mut egui::Ui, pal: &GlassPalette) {
        let card = glass_card(pal, 20, 16).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                egui::Grid::new("tuning_glass_grid")
                    .num_columns(2)
                    .spacing([20.0, 12.0])
                    .min_col_width(110.0)
                    .show(ui, |ui| {
                        ui.label(RichText::new("Glass").color(pal.text_secondary));
                        let ctx = ui.ctx().clone();
                        if segmented_pill(
                            ui,
                            pal,
                            &mut self.config.dark_mode,
                            &[
                                (true, "Obsidian", Some(pal.accent_blue)),
                                (false, "Porcelain", Some(pal.accent_blue)),
                            ],
                        ) {
                            GlassPalette::for_theme(self.config.dark_mode).apply_to_egui(&ctx);
                        }
                        ui.end_row();

                        ui.label(RichText::new("Cursor").color(pal.text_secondary));
                        segmented_pill(
                            ui,
                            pal,
                            &mut self.config.cursor_preset,
                            &[
                                (
                                    CursorSpeedPreset::Deliberate,
                                    "Deliberate",
                                    Some(pal.accent_blue),
                                ),
                                (
                                    CursorSpeedPreset::Balanced,
                                    "Balanced",
                                    Some(pal.accent_blue),
                                ),
                                (CursorSpeedPreset::Fast, "Fast", Some(pal.accent_violet)),
                            ],
                        );
                        ui.end_row();

                        ui.label(RichText::new("Sleep").color(pal.text_secondary));
                        segmented_pill(
                            ui,
                            pal,
                            &mut self.config.sleep_mode,
                            &[
                                (
                                    SleepMode::ElapsedCredit,
                                    "Elapsed Credit",
                                    Some(pal.accent_blue),
                                ),
                                (SleepMode::Relative, "Relative", Some(pal.accent_blue)),
                            ],
                        );
                        ui.end_row();

                        ui.label(RichText::new("目标窗口").color(pal.text_secondary));
                        ui.add_enabled(
                            !self.busy && self.mcp_url.is_none(),
                            egui::TextEdit::singleline(&mut self.target_window)
                                .desired_width(365.)
                                .hint_text("可选 · 前台标题须包含此文字，例如 Google Chrome"),
                        );
                        ui.end_row();
                        ui.label(RichText::new("Vision").color(pal.text_secondary));
                        segmented_pill(
                            ui,
                            pal,
                            &mut self.config.inspect_hd_preview,
                            &[
                                (false, "768 Cruise", Some(pal.accent_blue)),
                                (true, "2048 HD", Some(pal.accent_violet)),
                            ],
                        );
                        ui.end_row();

                        ui.label(RichText::new("Reasoning").color(pal.text_secondary));
                        egui::ComboBox::from_id_salt("glass_reasoning")
                            .selected_text(format!("{:?}", self.config.reasoning_effort))
                            .show_ui(ui, |ui| {
                                for &r in REASONING_LEVELS {
                                    ui.selectable_value(
                                        &mut self.config.reasoning_effort,
                                        r,
                                        format!("{r:?}"),
                                    );
                                }
                            });
                        ui.end_row();

                        if self.config.active_profile().vendor == ProviderVendor::GeminiLive {
                            ui.label(RichText::new("Voice").color(pal.text_secondary));
                            ui.checkbox(
                                &mut self.voice,
                                "任务期间向 Gemini Live 发送麦克风音频并播放回复",
                            );
                            ui.end_row();
                        }
                        ui.label(RichText::new("Loop").color(pal.text_secondary));
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut self.config.max_steps)
                                    .range(1..=40)
                                    .suffix(" steps"),
                            );
                            ui.add_space(8.0);
                            ui.add(
                                egui::DragValue::new(&mut self.config.step_delay_ms)
                                    .range(0..=2000)
                                    .speed(25)
                                    .suffix(" ms"),
                            );
                            ui.add_space(8.0);
                            ui.add(
                                egui::DragValue::new(&mut self.config.jpeg_quality)
                                    .range(35..=95)
                                    .prefix("JPEG ")
                                    .suffix("%"),
                            );
                        });
                        ui.end_row();
                    });

                ui.add_space(10.0);
                Frame::NONE
                    .fill(pal.surface_input)
                    .stroke(Stroke::new(1.0, pal.rim_subtle))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut self.config.custom_instructions)
                                .frame(Frame::NONE)
                                .desired_rows(2)
                                .desired_width(f32::INFINITY)
                                .hint_text(
                                    RichText::new("Custom rules (optional)...")
                                        .color(pal.text_tertiary),
                                ),
                        );
                    });

                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Safety  ·  {} checks  ·  {} blocked  ·  {} confirms",
                            self.safety_stats.checks_run,
                            self.safety_stats.blocked,
                            self.safety_stats.confirms_required
                        ))
                        .size(11.5)
                        .color(pal.text_tertiary),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if glass_chip(ui, pal, "Save", true, Some(pal.accent_blue)).clicked() {
                            self.save_config();
                        }
                        if let Ok(exe) = std::env::current_exe() {
                            for (name, file) in [
                                ("Wet Lab", "MSD-WetLab"),
                                ("G1 Lab", "MSD-G1"),
                                ("Arm Lab", "MSD-ArmLab"),
                            ] {
                                let path = exe.with_file_name(format!(
                                    "{file}{}",
                                    std::env::consts::EXE_SUFFIX
                                ));
                                if !self.busy
                                    && path.is_file()
                                    && glass_chip(ui, pal, name, false, Some(pal.accent_emerald))
                                        .clicked()
                                {
                                    if let Err(error) = std::process::Command::new(path).spawn() {
                                        self.show_toast(format!("{name}  {error}"), false);
                                    }
                                }
                            }
                        }
                    });
                });
            });
        });
        paint_top_specular(ui, card.response.rect, pal, 20.0);
    }

    fn render_activity_drawer(&mut self, ui: &mut egui::Ui, pal: &GlassPalette) {
        let card = glass_card(pal, 20, 14).show(ui, |ui| {
            // Compact system health pill strip (zero prose!)
            ui.horizontal_wrapped(|ui| {
                if let Some(doc) = &self.doctor {
                    let net_tip = if doc.proxy_warnings.is_empty() {
                        format!("{} ({}) · No Proxy+TUN conflict", doc.os, doc.arch)
                    } else {
                        doc.proxy_warnings.join("\n")
                    };
                    let display_tip = format!("DXGI: {}\nGDI: {}", doc.dxgi_status, doc.gdi_status);
                    for (name, ok, tip) in [
                        ("DXGI", doc.dxgi_status.starts_with("OK"), display_tip),
                        (
                            "Audio",
                            doc.audio_status.starts_with("Available"),
                            doc.audio_status.clone(),
                        ),
                        ("Net", !doc.proxy_conflict, net_tip),
                        ("WebRTC", doc.field_trials_ok, "6/6 Field Trials".into()),
                        ("Keys", doc.codex_oauth_found, doc.env_keys_summary.clone()),
                    ] {
                        Frame::NONE
                            .fill(pal.surface_input)
                            .corner_radius(CornerRadius::same(255))
                            .inner_margin(Margin::symmetric(8, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    paint_status_dot(
                                        ui,
                                        if ok {
                                            pal.accent_emerald
                                        } else {
                                            pal.accent_amber
                                        },
                                        6.0,
                                    );
                                    ui.label(
                                        RichText::new(name).size(11.0).color(pal.text_secondary),
                                    );
                                });
                            })
                            .response
                            .on_hover_text(tip);
                    }
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if glass_chip(ui, pal, "Clear", false, None).clicked() {
                        self.logs.clear();
                    }
                    if glass_chip(
                        ui,
                        pal,
                        "Services",
                        self.show_services_accordion,
                        Some(pal.accent_violet),
                    )
                    .clicked()
                    {
                        self.show_services_accordion = !self.show_services_accordion;
                    }
                });
            });

            if self.show_services_accordion {
                ui.add_space(6.0);
                Frame::NONE
                    .fill(pal.surface_input)
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::symmetric(10, 8))
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut self.config.gateway_port)
                                    .range(1024..=65535)
                                    .prefix("Gateway :"),
                            );
                            if self.gateway_url.is_none() {
                                if glass_chip(ui, pal, "Start", false, Some(pal.accent_emerald))
                                    .clicked()
                                {
                                    self.worker.send(WorkerCmd::StartGateway {
                                        port: self.config.gateway_port,
                                    });
                                }
                            } else if glass_chip(ui, pal, "Stop", true, Some(pal.accent_coral))
                                .clicked()
                            {
                                self.worker.send(WorkerCmd::StopGateway);
                            }

                            ui.separator();

                            ui.add(
                                egui::DragValue::new(&mut self.config.mcp_port)
                                    .range(1024..=65535)
                                    .prefix("MCP :"),
                            );
                            if self.mcp_url.is_none() && !self.busy {
                                if glass_chip(ui, pal, "Start", false, Some(pal.accent_emerald))
                                    .clicked()
                                {
                                    self.worker.send(WorkerCmd::StartMcpHttp {
                                        target_window: self.target_window.trim().to_owned(),
                                        observe_only: self.observe_only,
                                        live: self.config.live_mode,
                                        port: self.config.mcp_port,
                                        bearer_token: self.config.mcp_bearer_token.clone(),
                                    });
                                }
                            } else if self.mcp_url.is_some()
                                && glass_chip(ui, pal, "Stop", true, Some(pal.accent_coral))
                                    .clicked()
                            {
                                self.worker.send(WorkerCmd::StopMcpHttp);
                            }

                            if glass_chip(ui, pal, "Copy Token", false, None).clicked() {
                                ui.ctx().copy_text(self.config.mcp_bearer_token.clone());
                                self.show_toast("MCP Bearer token copied", true);
                            }
                        });
                    });
            }

            ui.add_space(6.0);
            egui::ScrollArea::vertical()
                .id_salt("glass_timeline")
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    if self.logs.is_empty() {
                        ui.centered_and_justified(|ui| {
                            ui.label(
                                RichText::new("No activity yet")
                                    .size(12.5)
                                    .color(pal.text_tertiary),
                            );
                        });
                    } else {
                        for entry in &self.logs {
                            let dot_col = match entry.level {
                                LogLevel::Info => pal.text_tertiary,
                                LogLevel::Action => pal.accent_blue,
                                LogLevel::Safety => pal.accent_amber,
                                LogLevel::Success => pal.accent_emerald,
                                LogLevel::Error => pal.accent_coral,
                            };
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                paint_status_dot(ui, dot_col, 6.0);
                                ui.label(
                                    RichText::new(&entry.timestamp)
                                        .monospace()
                                        .size(11.0)
                                        .color(pal.text_tertiary),
                                );
                                ui.label(
                                    RichText::new(&entry.message)
                                        .size(12.5)
                                        .color(pal.text_primary),
                                );
                            });
                        }
                    }
                });
        });
        paint_top_specular(ui, card.response.rect, pal, 20.0);
    }
}

impl eframe::App for MySkyDiveApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        egui::Rgba::TRANSPARENT.to_array()
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.drain_worker_events(&ctx);

        // Double-Escape instant emergency stop
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            let now = Instant::now();
            if let Some(prev) = self.last_esc_press {
                if now.duration_since(prev).as_millis() <= 1_000 {
                    self.worker.emergency_stop();
                    self.last_esc_press = None;
                } else {
                    self.last_esc_press = Some(now);
                }
            } else {
                self.last_esc_press = Some(now);
            }
        }

        let pal = GlassPalette::for_theme(self.config.dark_mode);
        let time_s = ctx.input(|i| i.time);
        let orb_mode = self.orb_mode();

        // Paint edge-to-edge translucent Apple Liquid Glass backdrop on the full viewport rect
        let bg_painter = ctx.layer_painter(egui::LayerId::background());
        let full_rect = ctx.content_rect();
        paint_atmospheric_backdrop(&bg_painter, full_rect, &pal, orb_mode, time_s);

        egui::CentralPanel::default()
            .frame(Frame::NONE.inner_margin(Margin::symmetric(16, 12)))
            .show(ui, |ui| {
                self.render_top_floating_bar(ui, &pal);
                ui.add_space(10.0);
                self.render_command_capsule(ui, &pal);
                self.render_confirm_sheet(ui, &pal);

                if self.pending_confirm.is_none()
                    && self.drawer != Drawer::None
                    && !self.compact_bar
                {
                    ui.add_space(10.0);
                    match self.drawer {
                        Drawer::Providers => {
                            ui.add_enabled_ui(!self.busy && self.mcp_url.is_none(), |ui| {
                                self.render_providers_drawer(ui, &pal)
                            });
                        }
                        Drawer::Viewport => self.render_viewport_drawer(ui, &pal),
                        Drawer::Tuning => self.render_tuning_drawer(ui, &pal),
                        Drawer::Activity => self.render_activity_drawer(ui, &pal),
                        Drawer::None => {}
                    }
                }

                // Subtle bottom-right frameless resize grip
                let grip_rect = egui::Rect::from_min_max(
                    egui::Pos2::new(full_rect.right() - 18.0, full_rect.bottom() - 18.0),
                    full_rect.right_bottom(),
                );
                let grip_resp =
                    ui.interact(grip_rect, ui.scope_id().with("glass_resize"), Sense::drag());
                if grip_resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeNwSe);
                }
                if grip_resp.drag_started() {
                    ctx.send_viewport_cmd(ViewportCommand::BeginResize(ResizeDirection::SouthEast));
                }
            });
    }
}

/// Loads OS CJK fallback font so Chinese & English typography stay crisp across Windows, macOS, and Linux.
fn install_cjk_fallback_fonts(ctx: &egui::Context) {
    let candidates: &[&str] = &[
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    ];
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "cjk_fallback".into(),
                egui::FontData::from_owned(bytes).into(),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push("cjk_fallback".into());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("cjk_fallback".into());
            ctx.set_fonts(fonts);
            return;
        }
    }
}
