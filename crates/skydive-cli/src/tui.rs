use std::io;
use std::time::Duration;

use anyhow::Result;
use crossterm::event::{self, Event, KeyCode, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Tabs};
use ratatui::Terminal;
use skydive_media::{AudioUplinkPipeline, MicState};
use skydive_protocol::{
    CRUISING_PATCH_BUDGET, DEFAULT_CONTEXT_TOKENS, DEFAULT_FPS_CAP, GUARDIAN_DENY_THRESHOLD,
    INSPECT_PATCH_BUDGET, SKYDIVE_WEBRTC_FIELD_TRIALS,
};
use skydive_transport::{detect_windows_proxy_tun_conflict, parse_field_trials};

use crate::session::{RuntimeOptions, SkydiveRuntime};

const TAB_TITLES: &[&str] = &["Live", "Safety & Media", "Transport & Storage", "System"];

pub async fn run_tui(opts: RuntimeOptions) -> Result<()> {
    let runtime = SkydiveRuntime::new(opts)?;
    let proxy_report = detect_windows_proxy_tun_conflict(&skydive_transport::ProxyConfig::default());
    let trials = parse_field_trials(SKYDIVE_WEBRTC_FIELD_TRIALS).ok();
    let audio = AudioUplinkPipeline::new();
    let mut tab_idx: usize = 0;
    let mut input = String::new();
    let mut log_lines: Vec<String> = vec![
        "MySkyDive Rust Console ready. Type a command and press Enter.".into(),
        "Try: 'demo', 'scroll down', 'teach me layers', or 'delete all files'.".into(),
        "Keys: Tab = switch view | Esc = quit".into(),
    ];

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let res = loop {
        terminal.draw(|f| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(3),
                    Constraint::Min(8),
                    Constraint::Length(3),
                ])
                .split(f.area());

            let titles: Vec<Line> = TAB_TITLES.iter().map(|t| Line::from(*t)).collect();
            let tabs = Tabs::new(titles)
                .block(Block::default().borders(Borders::ALL).title(" MySkyDive (Rust) "))
                .select(tab_idx)
                .highlight_style(
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                );
            f.render_widget(tabs, chunks[0]);

            match tab_idx {
                0 => {
                    let lines: Vec<Line> = log_lines
                        .iter()
                        .rev()
                        .take(chunks[1].height.saturating_sub(2) as usize)
                        .rev()
                        .map(|s| Line::from(s.as_str()))
                        .collect();
                    let body = Paragraph::new(lines).block(
                        Block::default()
                            .borders(Borders::ALL)
                            .title(format!(" Live Session [{}] ", runtime.provider.name())),
                    );
                    f.render_widget(body, chunks[1]);
                }
                1 => {
                    let stats = runtime.safety.lock().stats().clone();
                    let lines = vec![
                        Line::from(format!(
                            "Vision Patch Grid: 32x32 | Cruising <= {CRUISING_PATCH_BUDGET} | Inspect <= {INSPECT_PATCH_BUDGET} | Hard cap <= 4096"
                        )),
                        Line::from(format!(
                            "Context Window: {DEFAULT_CONTEXT_TOKENS} tokens | FPS Cap: {DEFAULT_FPS_CAP}"
                        )),
                        Line::from(format!(
                            "Audio Pipeline: 48 kHz Stereo Uplink-Only | Mic State: {:?} (no VoiceProcessingIO)",
                            audio.mic_state()
                        )),
                        Line::from(format!(
                            "Safety Gate: Tier-1 + Tier-2 Sync | Threshold: {GUARDIAN_DENY_THRESHOLD} | Mode: confession"
                        )),
                        Line::from(format!(
                            "Safety Stats: checks={}, escalations={}, blocked={}, confirms={}",
                            stats.checks_run, stats.tier1_escalations, stats.blocked, stats.confirms_required
                        )),
                        Line::from(format!(
                            "Overlay Canvases: {} / 32 | Theme & WDA_EXCLUDEFROMCAPTURE enabled",
                            runtime.overlay_scene.lock().canvas_count()
                        )),
                    ];
                    let body = Paragraph::new(lines).block(
                        Block::default()
                            .borders(Borders::ALL)
                            .title(" Safety & Media Pipeline "),
                    );
                    f.render_widget(body, chunks[1]);
                }
                2 => {
                    let ft_summary = match &trials {
                        Some(ft) => format!(
                            "DTLS1.3={}, SCTP-SNAP={}, ICE-DTLS={}, PadInSilence={}, MinPkt0={}",
                            ft.force_dtls_13,
                            ft.sctp_snap,
                            ft.ice_handshake_dtls,
                            ft.pacer_pad_in_silence,
                            ft.bwe_min_packet_size_zero
                        ),
                        None => "unavailable".into(),
                    };
                    let lines = vec![
                        Line::from("Transport: POST /realtime/sd | Pre-negotiated DataChannel dcid=0 (65536B)"),
                        Line::from(format!("Field Trials: {ft_summary}")),
                        Line::from(format!(
                            "Windows Proxy+TUN Conflict: {} (recommended={:?})",
                            proxy_report.has_conflict,
                            proxy_report.recommended_mode
                        )),
                        Line::from("Storage: SQLite WAL | Domain 1 Server-Sealed (HKDF-SHA256 + AES-256-GCM)"),
                        Line::from("Storage: Domain 2 Local DPAPI rtc_reservation | Blob cap 8 MiB | Snapshot cap 7 MiB"),
                    ];
                    let body = Paragraph::new(lines).block(
                        Block::default()
                            .borders(Borders::ALL)
                            .title(" Transport & Storage "),
                    );
                    f.render_widget(body, chunks[1]);
                }
                _ => {
                    let lines = vec![
                        Line::from(format!("OS: {} ({})", std::env::consts::OS, std::env::consts::ARCH)),
                        Line::from(format!("Live Input Mode: {}", runtime.opts.live)),
                        Line::from(format!("Cursor Preset: {:?}", runtime.opts.cursor_preset)),
                        Line::from(format!("Sleep Mode: {:?}", runtime.opts.sleep_mode)),
                        Line::from(format!(
                            "Mic Check: {:?}",
                            if audio.mic_state() == MicState::Off {
                                "Standby (pure uplink)"
                            } else {
                                "Active"
                            }
                        )),
                        Line::from("Emergency Stop: Double-Esc (1000 ms window) | Magic tag: SKYDIVE1"),
                    ];
                    let body = Paragraph::new(lines)
                        .block(Block::default().borders(Borders::ALL).title(" System "));
                    f.render_widget(body, chunks[1]);
                }
            }

            let prompt_line = Line::from(vec![
                Span::styled("> ", Style::default().fg(Color::Green)),
                Span::raw(input.as_str()),
            ]);
            let composer = Paragraph::new(prompt_line)
                .block(Block::default().borders(Borders::ALL).title(" Prompt (Enter to run) "));
            f.render_widget(composer, chunks[2]);
        })?;

        if event::poll(Duration::from_millis(50))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                match key.code {
                    KeyCode::Esc => break Ok(()),
                    KeyCode::Tab => tab_idx = (tab_idx + 1) % TAB_TITLES.len(),
                    KeyCode::Backspace => {
                        input.pop();
                    }
                    KeyCode::Char(c) => input.push(c),
                    KeyCode::Enter => {
                        let cmd = std::mem::take(&mut input);
                        if !cmd.trim().is_empty() {
                            match runtime.run_turn(&cmd).await {
                                Ok(rep) => {
                                    log_lines.push(format!(
                                        "[> {}] exec={} blk={} confirm={} ({:.2} ms)",
                                        cmd,
                                        rep.commands_executed,
                                        rep.commands_blocked,
                                        rep.confirm_gates_triggered,
                                        rep.total_elapsed_ms
                                    ));
                                    if !rep.text_output.is_empty() {
                                        log_lines.push(format!("  {}", rep.text_output));
                                    }
                                }
                                Err(err) => {
                                    log_lines.push(format!("[ERR] {err}"));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    };

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    res
}
