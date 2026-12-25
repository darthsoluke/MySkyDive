use skydive_runtime as session;
mod tui;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;
use skydive_media::{
    extract_all_seis, inject_dual_sei, CpalMicCapture, DxgiCapturer, GdiCapturer,
    MultiDisplayCompositor, ScreenCapturer, SyntheticCapturer, TileBudgetScaler, TimingSei,
    ViewSei,
};
#[cfg(windows)]
use skydive_overlay::Win32OverlayWindow;
use skydive_protocol::{
    CursorSpeedPreset, DisplayBounds, DisplayInfo, InstantCommandMatcher, ReasoningEffort,
    SessionConfig, SleepMode, TransportOffer, SKYDIVE_WEBRTC_FIELD_TRIALS,
};
use skydive_providers::{bind_http, default_codex_auth_path, load_env_credentials, McpServer};
use skydive_safety_storage::{
    generate_master_key, HkdfAesGcmSeal, InMemoryVfs, SafetyCoordinator, SkydiveStore, Tier1Probe,
    VirtualFileSystem,
};
use skydive_transport::{
    detect_windows_proxy_tun_conflict, parse_field_trials, start_local_signaling_server,
    start_local_signaling_server_with_config, EventChannel, LocalGatewayConfig,
    LoopbackChannelPair, ProxyConfig, SdpOfferBuilder, SignalingAuth, SignalingClient,
    TransportSettings, DEFAULT_DC_ID,
};
use tracing_subscriber::EnvFilter;

use crate::session::{RuntimeMcpHost, RuntimeOptions, SkydiveRuntime};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCursorSpeed {
    Deliberate,
    Balanced,
    Fast,
}

impl From<CliCursorSpeed> for CursorSpeedPreset {
    fn from(v: CliCursorSpeed) -> Self {
        match v {
            CliCursorSpeed::Deliberate => CursorSpeedPreset::Deliberate,
            CliCursorSpeed::Balanced => CursorSpeedPreset::Balanced,
            CliCursorSpeed::Fast => CursorSpeedPreset::Fast,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSleepMode {
    Relative,
    ElapsedCredit,
}

impl From<CliSleepMode> for SleepMode {
    fn from(v: CliSleepMode) -> Self {
        match v {
            CliSleepMode::Relative => SleepMode::Relative,
            CliSleepMode::ElapsedCredit => SleepMode::ElapsedCredit,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "myskydive",
    version,
    about = "Full-featured clean-room Rust implementation of OpenAI Skydive"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Serve DeepSeek control for MSD Arm Lab via JSON lines on stdin/stdout
    Arm,
    /// Plan G1 simulation actions from a selected object, prompt and rendered frame (JSON lines)
    Lab,
    /// Persistent robot audio, optical frames and skill calls (JSONL v1)
    LabLive,
    /// Save DEEPSEEK_API_KEY in the local MSD profile (DPAPI on Windows, mode 0600 on Unix)
    ConfigureDeepseek,
    /// Run a single Skydive turn end-to-end across all subsystems
    Run {
        prompt: String,
        #[arg(long, default_value = "mock:demo")]
        provider: String,
        /// Enable real Win32 capture and SendInput (defaults to safe simulated dry-run)
        #[arg(long)]
        live: bool,
        #[arg(long, value_enum, default_value = "fast")]
        speed: CliCursorSpeed,
        #[arg(long, value_enum, default_value = "elapsed-credit")]
        sleep_mode: CliSleepMode,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Run a multi-step visual agent with DeepSeek Flash (Gemini Live for voice)
    Agent {
        goal: String,
        /// Provider spec (deepseek:deepseek-flash, gemini-live:gemini-4-live or mock:demo)
        #[arg(long)]
        provider: Option<String>,
        /// Enable real Windows desktop capture and SendInput (omit to preview in safe dry-run)
        #[arg(long)]
        live: bool,
        /// Restrict capture and actions to a foreground window whose title contains this text
        #[arg(long, default_value = "")]
        target_window: String,
        /// Enable microphone input and spoken Gemini Live responses for this task
        #[arg(long)]
        voice: bool,
        /// Capture the real screen while simulating all input
        #[arg(long, conflicts_with = "live")]
        observe_only: bool,
        /// Show live Win32 click-through overlay while the agent works
        #[arg(long)]
        overlay: bool,
        #[arg(long, default_value_t = 12)]
        max_steps: usize,
        #[arg(long, default_value_t = 0)]
        step_delay_ms: u64,
        #[arg(long, value_enum, default_value = "balanced")]
        speed: CliCursorSpeed,
        #[arg(long, value_enum, default_value = "elapsed-credit")]
        sleep_mode: CliSleepMode,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Inspect local displays, audio devices, proxy/TUN conflicts, and credentials
    Doctor {
        #[arg(long)]
        json: bool,
    },
    /// Run micro-benchmarks across scaling, SEI, compositor, safety, DSL, overlay, SQLite, and signaling
    Bench {
        #[arg(long, default_value_t = 200)]
        iterations: usize,
        #[arg(long)]
        json: bool,
    },
    /// Run an offline self-check verifying all 7 crates collaborate cleanly
    SelfCheck {
        #[arg(long)]
        json: bool,
    },
    /// Start the local loopback Skydive HTTP signaling server (POST /realtime/sd)
    Gateway {
        #[arg(long, default_value_t = 18765)]
        port: u16,
    },
    /// Serve the 6 canonical Skydive MCP tools over stdio or authenticated loopback HTTP
    Mcp {
        #[arg(long)]
        http: Option<u16>,
        #[arg(long)]
        token: Option<String>,
        #[arg(long, default_value = "mock:demo")]
        provider: String,
        #[arg(long)]
        live: bool,
    },
    /// Show the native Win32 click-through WDA_EXCLUDEFROMCAPTURE overlay demo
    OverlayDemo {
        #[arg(long, default_value_t = 3)]
        seconds: u64,
    },
    /// Launch the 4-tab ratatui terminal console
    Ui {
        #[arg(long, default_value = "mock:demo")]
        provider: String,
        #[arg(long)]
        live: bool,
    },
    /// Apply a `*** Begin Patch` VFS patch to a temporary in-memory or SQLite-sealed VFS
    VfsApply {
        #[arg(long)]
        patch: PathBuf,
        #[arg(long)]
        db: Option<PathBuf>,
    },
    /// Print full architectural capability matrix
    Info,
}

fn attach_console(rt: &mut SkydiveRuntime, json: bool) {
    use std::io::IsTerminal;
    let cancel = rt.cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel.send_replace(true);
        }
    });
    if json || !std::io::stdin().is_terminal() {
        return;
    }
    rt.notify = Some(Arc::new(|ev| match ev {
        session::RuntimeEvent::Confirm(title, description, summary, tx) => {
            eprintln!("{title} — {description} [{summary}]  Approve? [y/N]");
            std::thread::spawn(move || {
                let mut reply = String::new();
                let approved = std::io::stdin().read_line(&mut reply).is_ok()
                    && reply.trim().eq_ignore_ascii_case("y");
                let _ = tx.send(approved);
            });
        }
        session::RuntimeEvent::Paused(reason, tx) => {
            eprintln!("Paused ({reason}). Switch to the correct app. Type y here to resume with a fresh observation.");
            std::thread::spawn(move || {
                let mut line = String::new();
                let ok = std::io::stdin().read_line(&mut line).is_ok()
                    && line.trim().eq_ignore_ascii_case("y");
                let _ = tx.send(ok);
            });
        }
        session::RuntimeEvent::Action(text, ms) => eprintln!("{ms:.0} ms · {text}"),
        _ => {}
    }));
}

#[tokio::main]
async fn main() -> Result<()> {
    #[cfg(windows)]
    unsafe {
        use windows::Win32::UI::HiDpi::{
            SetThreadDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        };
        SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env())
        .with_target(false)
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Arm => session::arm::serve().await?,
        Commands::LabLive => session::lab::live_bridge::serve().await?,
        Commands::Lab => session::lab::serve().await?,
        Commands::ConfigureDeepseek => {
            let key = load_env_credentials()
                .deepseek_api_key
                .context("DEEPSEEK_API_KEY is not set")?;
            let (mut cfg, path) = session::config::GuiConfig::load_or_default()?;
            cfg.configure_deepseek(key);
            cfg.save_to_path(&path)?;
            println!(
                "DeepSeek V4.1 Flash 1214 · deepseek-flash · {}",
                path.display()
            );
        }
        #[cfg(not(windows))]
        Commands::Run { live: true, .. }
        | Commands::Agent { live: true, .. }
        | Commands::Agent {
            observe_only: true, ..
        }
        | Commands::Agent { overlay: true, .. }
        | Commands::Ui { live: true, .. }
        | Commands::Mcp { live: true, .. }
        | Commands::OverlayDemo { .. } => {
            anyhow::bail!("Desktop capture, input and overlays require Windows. Use 'myskydive lab' for the G1 simulator or run without desktop flags.")
        }
        Commands::Run {
            prompt,
            provider,
            live,
            speed,
            sleep_mode,
            db,
            json: as_json,
        } => {
            let mut rt = SkydiveRuntime::new(RuntimeOptions {
                provider_spec: provider,
                live,
                cursor_preset: speed.into(),
                sleep_mode: sleep_mode.into(),
                reasoning_effort: ReasoningEffort::High,
                custom_instructions: None,
                db_path: db,
                jpeg_quality: 78,
            })?;
            attach_console(&mut rt, as_json);
            let report = rt.run_turn(&prompt).await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("Provider: {} (live={})", report.provider, report.live_mode);
                println!(
                    "Frame: {}x{} ({} 32x32 tiles, {} KB JPEG) | Target bitrate: {:.2} Mbps",
                    report.picture_width,
                    report.picture_height,
                    report.total_tiles,
                    report.jpeg_bytes / 1024,
                    report.target_bitrate_bps as f64 / 1_000_000.0,
                );
                println!(
                    "Commands: recv={} exec={} blocked={} confirm_gates={} writes={}",
                    report.commands_received,
                    report.commands_executed,
                    report.commands_blocked,
                    report.confirm_gates_triggered,
                    report.writes_persisted
                );
                if !report.text_output.is_empty() {
                    println!("Text: {}", report.text_output);
                }
                for line in &report.executed_summary {
                    println!("  - {line}");
                }
                println!(
                    "Latency: first_event={:.2} ms | total={:.2} ms",
                    report.first_event_ms.unwrap_or(0.0),
                    report.total_elapsed_ms
                );
            }
        }
        Commands::Agent {
            goal,
            provider,
            live,
            voice,
            target_window,
            observe_only,
            overlay,
            max_steps,
            step_delay_ms,
            speed,
            sleep_mode,
            db,
            json: as_json,
        } => {
            let mut rt = SkydiveRuntime::new(RuntimeOptions {
                provider_spec: provider.unwrap_or_else(|| {
                    if voice {
                        "gemini-live:gemini-4-live".into()
                    } else {
                        "deepseek:deepseek-flash".into()
                    }
                }),
                live,
                cursor_preset: speed.into(),
                sleep_mode: sleep_mode.into(),
                reasoning_effort: ReasoningEffort::High,
                custom_instructions: None,
                db_path: db,
                jpeg_quality: 78,
            })?;
            rt.capture_desktop |= observe_only;
            rt.voice = voice;
            rt.target_window = target_window.trim().to_owned();
            attach_console(&mut rt, as_json);
            let report = rt
                .run_agent_loop(&goal, max_steps, step_delay_ms, overlay)
                .await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Agent finished: provider={} live={} steps={} reason={} total={:.1} ms",
                    report.provider,
                    report.live_mode,
                    report.steps_completed,
                    report.stop_reason,
                    report.total_elapsed_ms
                );
                println!(
                    "Captured {} frames, uplink {} frames, first command {}",
                    report.frames_captured,
                    report.frames_sent,
                    report
                        .first_action_ms
                        .map(|ms| format!("{ms:.0} ms"))
                        .unwrap_or_else(|| "none".into())
                );
                for (i, step) in report.steps.iter().enumerate() {
                    println!(
                        "  [Step {}] {}x{} ({} KB JPEG) exec={} blocked={} confirm={} first={:.0} ms total={:.0} ms",
                        i + 1,
                        step.picture_width,
                        step.picture_height,
                        step.jpeg_bytes / 1024,
                        step.commands_executed,
                        step.commands_blocked,
                        step.confirm_gates_triggered,
                        step.first_event_ms.unwrap_or(0.0),
                        step.total_elapsed_ms,
                    );
                    for cmd in &step.executed_summary {
                        println!("      -> {cmd}");
                    }
                }
            }
        }
        Commands::Doctor { json: as_json } => cmd_doctor(as_json)?,
        Commands::Bench {
            iterations,
            json: as_json,
        } => cmd_bench(iterations.max(10), as_json).await?,
        Commands::SelfCheck { json: as_json } => {
            let report = SkydiveRuntime::run_self_check().await?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("MySkyDive Self-Check: {}", report["status"]);
                println!("{}", serde_json::to_string_pretty(&report["checks"])?);
                println!("Timings (ms): {}", report["timings_ms"]);
            }
        }
        Commands::Gateway { port } => {
            let mut cfg = LocalGatewayConfig::default();
            cfg.bind_addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            let server = start_local_signaling_server_with_config(cfg).await?;
            println!(
                "Local Skydive signaling gateway listening on {}",
                server.endpoint_url
            );
            println!("Press Ctrl+C to stop.");
            tokio::signal::ctrl_c().await?;
        }
        Commands::Mcp {
            http,
            token,
            provider,
            live,
        } => {
            let rt = SkydiveRuntime::new(RuntimeOptions {
                provider_spec: provider,
                live,
                ..Default::default()
            })?;
            let host = Arc::new(RuntimeMcpHost::new(Arc::new(rt)));
            let server = Arc::new(McpServer::new(host));
            if let Some(port) = http {
                let bearer = token
                    .or_else(|| std::env::var("MYSKYDIVE_MCP_TOKEN").ok())
                    .context("HTTP MCP mode requires --token or MYSKYDIVE_MCP_TOKEN")?;
                let serve = bind_http(server, port, bearer).await?;
                eprintln!("MCP HTTP server listening on http://127.0.0.1:{port}/mcp");
                serve.await?;
            } else {
                server.run_stdio().await?;
            }
        }
        #[cfg(windows)]
        Commands::OverlayDemo { seconds } => {
            let w = 1280u32;
            let h = 720u32;
            let scene = SkydiveRuntime::build_demo_overlay_scene(w, h);
            let canvas = scene.render_composite();
            match Win32OverlayWindow::new_at(64, 64, w, h) {
                Ok(win) => {
                    win.present_rgba(&canvas)?;
                    println!(
                        "Win32 click-through overlay presented ({w}x{h}, WDA_EXCLUDEFROMCAPTURE=0x11) for {seconds}s..."
                    );
                    tokio::time::sleep(session::sleep_millis(seconds.saturating_mul(1000))).await;
                }
                Err(err) => {
                    println!(
                        "Headless overlay fallback (rendered {} RGBA bytes offline): {err}",
                        canvas.as_bytes().len()
                    );
                }
            }
        }
        Commands::Ui { provider, live } => {
            tui::run_tui(RuntimeOptions {
                provider_spec: provider,
                live,
                ..Default::default()
            })
            .await?;
        }
        Commands::VfsApply { patch, db } => {
            let patch_text = std::fs::read_to_string(&patch)
                .with_context(|| format!("reading patch file {}", patch.display()))?;
            let report = if let Some(path) = db {
                let store = SkydiveStore::open(path)?;
                let key = generate_master_key();
                let seal = HkdfAesGcmSeal::for_server_sealed(&key, None)?;
                let mut vfs = skydive_safety_storage::SealedStoreVfs::new(&store, &seal);
                vfs.apply_patch(&patch_text)?
            } else {
                let mut vfs = InMemoryVfs::new();
                vfs.apply_patch(&patch_text)?
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "added": report.added,
                    "updated": report.updated,
                    "deleted": report.deleted,
                }))?
            );
        }
        Commands::Info => {
            let info = json!({
                "name": "MySkyDive",
                "version": env!("CARGO_PKG_VERSION"),
                "crates": [
                    "skydive-protocol",
                    "skydive-media",
                    "skydive-transport",
                    "skydive-input",
                    "skydive-overlay",
                    "skydive-safety-storage",
                    "skydive-providers",
                    "skydive-cli"
                ],
                "protocol": skydive_protocol::PROTOCOL_VERSION,
                "commands_supported": 33,
                "symbolic_hotkeys": skydive_protocol::SYMBOLIC_HOTKEYS.len(),
                "ink_tools": skydive_overlay::ALL_INK_TOOLS.len(),
                "ink_gestures": skydive_overlay::ALL_INK_GESTURES.len(),
                "max_canvases": skydive_protocol::MAX_CANVAS_WINDOWS,
                "vision_patch_px": skydive_protocol::PATCH_SIZE_PX,
                "cruising_budget": skydive_protocol::CRUISING_PATCH_BUDGET,
                "inspect_budget": skydive_protocol::INSPECT_PATCH_BUDGET,
                "hard_max_budget": skydive_protocol::HARD_MAX_PATCH_BUDGET,
                "field_trials": SKYDIVE_WEBRTC_FIELD_TRIALS,
                "mcp_tools": skydive_providers::CANONICAL_MCP_TOOLS,
            });
            println!("{}", serde_json::to_string_pretty(&info)?);
        }
    }
    Ok(())
}

fn cmd_doctor(as_json: bool) -> Result<()> {
    let dxgi_displays = match DxgiCapturer::new() {
        Ok(c) => Ok(c.list_displays()),
        Err(e) => Err(e.to_string()),
    };
    let gdi_displays = match GdiCapturer::new() {
        Ok(c) => Ok(c.list_displays()),
        Err(e) => Err(e.to_string()),
    };
    let mic_status = match CpalMicCapture::open() {
        Ok(_) => "available".to_string(),
        Err(e) => format!("unavailable ({e})"),
    };
    let proxy_report = detect_windows_proxy_tun_conflict(&ProxyConfig::default());
    let trials = parse_field_trials(SKYDIVE_WEBRTC_FIELD_TRIALS)?;
    let env = load_env_credentials();
    let deepseek_profile = session::config::GuiConfig::load_or_default()?
        .0
        .deepseek()
        .is_some_and(|p| !p.api_key.is_empty());
    let codex_auth_exists = default_codex_auth_path()
        .map(|p| p.exists())
        .unwrap_or(false);

    let report = json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "desktop_supported": cfg!(windows),
        "dxgi_displays": dxgi_displays.as_ref().map(|v| v.len()).ok(),
        "dxgi_error": dxgi_displays.as_ref().err(),
        "gdi_displays": gdi_displays.as_ref().map(|v| v.len()).ok(),
        "gdi_error": gdi_displays.as_ref().err(),
        "audio_mic_48k_uplink": mic_status,
        "proxy_tun_conflict": {
            "has_conflict": proxy_report.has_conflict,
            "warnings": proxy_report.warnings,
            "recommended_mode": proxy_report.recommended_mode,
        },
        "webrtc_field_trials": {
            "force_dtls_13": trials.force_dtls_13,
            "sctp_snap": trials.sctp_snap,
            "ice_handshake_dtls": trials.ice_handshake_dtls,
            "pacer_pad_in_silence": trials.pacer_pad_in_silence,
            "bwe_min_packet_size_zero": trials.bwe_min_packet_size_zero,
        },
        "credentials_present": {
            "codex_auth_json": codex_auth_exists,
            "OPENAI_API_KEY": env.openai_api_key.is_some(),
            "DEEPSEEK_API_KEY": env.deepseek_api_key.is_some(),
            "deepseek_profile":deepseek_profile,
            "OPENROUTER_API_KEY": env.openrouter_api_key.is_some(),
            "GEMINI_API_KEY": env.gemini_api_key.is_some(),
            "OLLAMA_BASE_URL": env.ollama_base_url.is_some(),
        }
    });

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "MySkyDive Doctor ({} {})",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        #[cfg(windows)]
        match &dxgi_displays {
            Ok(d) => println!("  [OK]   DXGI Desktop Duplication: {} display(s)", d.len()),
            Err(e) => println!("  [WARN] DXGI unavailable: {e}"),
        }
        #[cfg(windows)]
        match &gdi_displays {
            Ok(d) => println!("  [OK]   GDI primary capture: {} display(s)", d.len()),
            Err(e) => println!("  [WARN] GDI unavailable: {e}"),
        }
        println!("  [INFO] Audio uplink (no VoiceProcessingIO): {mic_status}");
        #[cfg(not(windows))]
        println!("  [INFO] Desktop capture, input and overlays are Windows-only. G1 simulation uses the separate lab command.");
        #[cfg(windows)]
        if proxy_report.has_conflict {
            println!("  [WARN] Windows Proxy + TUN conflict detected!");
            for w in &proxy_report.warnings {
                println!("         - {w}");
            }
        } else {
            println!("  [OK]   No Windows Proxy + TUN conflict detected");
        }
        println!(
            "  [OK]   WebRTC Field Trials: 6/6 parsed (DTLS1.3={}, SCTP-SNAP={}, PadInSilence={})",
            trials.force_dtls_13, trials.sctp_snap, trials.pacer_pad_in_silence
        );
        println!(
            "  [INFO] Codex OAuth file: {} | API keys: OpenAI={}, DeepSeek={}, OpenRouter={}, Gemini={}",
            codex_auth_exists,
            env.openai_api_key.is_some(),
            env.deepseek_api_key.is_some() || deepseek_profile,
            env.openrouter_api_key.is_some(),
            env.gemini_api_key.is_some(),
        );
    }
    Ok(())
}

fn percentile_ms(samples: &mut [f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() - 1) as f64 * p).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

async fn cmd_bench(iterations: usize, as_json: bool) -> Result<()> {
    let scaler = TileBudgetScaler::default();
    let mut scale_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t = Instant::now();
        let _ = scaler.plan(3840, 2160);
        scale_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let idr = vec![0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00, 0x03, 0x01];
    let timing = TimingSei {
        ntp_pts: 4_006_316_013_182,
        submit_mono_us: 123_456,
        display_time_us: 123_000,
    };
    let view = ViewSei {
        view: 1,
        cursor_display: 1,
        cursor_x: 960,
        cursor_y: 540,
    };
    let mut sei_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t = Instant::now();
        let au = inject_dual_sei(&idr, &timing, Some(&view));
        let parsed = extract_all_seis(&au);
        assert!(parsed.timing.is_some() && parsed.view.is_some());
        sei_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let displays = vec![DisplayInfo {
        index: 1,
        name: "Primary".into(),
        bounds: DisplayBounds {
            x: 0.0,
            y: 0.0,
            width: 1280.0,
            height: 720.0,
        },
        pixel_width: 1280,
        pixel_height: 720,
        scale_factor: 1.0,
        is_primary: true,
    }];
    let mut synth = SyntheticCapturer::new(displays.clone());
    let f1 = synth.capture_displays()?;
    let mut comp = MultiDisplayCompositor::new();
    let mut comp_ms = Vec::with_capacity(iterations.min(30));
    for _ in 0..iterations.min(30) {
        let t = Instant::now();
        let _ = comp.composite(&displays, &f1, 1, Some((640, 360)))?;
        comp_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let probe = Tier1Probe::default();
    let mut safety_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t = Instant::now();
        let _ = probe.evaluate_text("click the search button and type rust");
        safety_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let mut matcher = InstantCommandMatcher::default();
    let mut instant_ms = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t = Instant::now();
        let _ = matcher.try_match("scroll down");
        instant_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let scene = SkydiveRuntime::build_demo_overlay_scene(640, 360);
    let mut overlay_ms = Vec::with_capacity(iterations.min(20));
    for _ in 0..iterations.min(20) {
        let t = Instant::now();
        let _ = scene.render_composite();
        overlay_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    let store = SkydiveStore::open_in_memory()?;
    let key = generate_master_key();
    let seal = HkdfAesGcmSeal::for_server_sealed(&key, None)?;
    let mut crypto_sql_ms = Vec::with_capacity(iterations.min(50));
    for i in 0..iterations.min(50) {
        let t = Instant::now();
        let enc = seal.seal(b"skydive-task-payload-benchmark-data")?;
        let dec = seal.unseal(&enc)?;
        assert_eq!(dec.len(), 35);
        store.put_task(&format!("t_{i}"), "ok", None, 1, &enc)?;
        crypto_sql_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // Loopback /realtime/sd signaling latency
    let gw = start_local_signaling_server().await?;
    let mut settings = TransportSettings::default();
    settings.endpoint_url = gw.endpoint_url.clone();
    let client = SignalingClient::new(
        settings,
        &ProxyConfig::default(),
        SignalingAuth::new("bench-token").with_account_id("bench-account"),
        std::time::Duration::from_secs(5),
    )?;
    let offer_sdp = SdpOfferBuilder::new().build();
    let mut sig_ms = Vec::with_capacity(20);
    for _ in 0..20 {
        let req = skydive_protocol::SignalingOfferRequest {
            session: SessionConfig::default(),
            transport: TransportOffer {
                transport_type: "webrtc".into(),
                dcid: DEFAULT_DC_ID,
                sdp: offer_sdp.clone(),
                instant_connect: Some(true),
            },
        };
        let t = Instant::now();
        let _ = client.send_offer(&req).await?;
        sig_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }

    // Loopback DC event roundtrip
    let pair = LoopbackChannelPair::new(64);
    let (dc_client, dc_server) = (pair.client, pair.server);
    let t_dc = Instant::now();
    dc_client
        .send_client_event(&skydive_protocol::ClientEvent::AudioClear {})
        .await?;
    let _ = dc_server.recv_client_event().await?;
    let dc_rt_ms = t_dc.elapsed().as_secs_f64() * 1000.0;

    // Sanity check coordinator
    let _ = SafetyCoordinator::default();

    let summary = json!({
        "iterations": iterations,
        "tile_plan_4k_p50_ms": percentile_ms(&mut scale_ms, 0.50),
        "dual_sei_inject_extract_p50_ms": percentile_ms(&mut sei_ms, 0.50),
        "compositor_720p_p50_ms": percentile_ms(&mut comp_ms, 0.50),
        "tier1_safety_probe_p50_ms": percentile_ms(&mut safety_ms, 0.50),
        "instant_command_match_p50_ms": percentile_ms(&mut instant_ms, 0.50),
        "overlay_render_360p_p50_ms": percentile_ms(&mut overlay_ms, 0.50),
        "seal_unseal_sqlite_p50_ms": percentile_ms(&mut crypto_sql_ms, 0.50),
        "loopback_realtime_sd_p50_ms": percentile_ms(&mut sig_ms, 0.50),
        "loopback_datachannel_ms": dc_rt_ms,
    });

    if as_json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!("MySkyDive Local Micro-Benchmarks ({iterations} iters):");
        for (k, v) in summary.as_object().unwrap() {
            if k != "iterations" {
                println!("  {k:<36} {:.4} ms", v.as_f64().unwrap_or(0.0));
            }
        }
    }
    Ok(())
}
