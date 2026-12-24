use crate::backend::{resolve_hotkey, InputBackend};
use crate::interruption::InterruptionMonitor;
use crate::kinematics::CursorKinematics;
use crate::InputError;
use async_trait::async_trait;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use skydive_protocol::{
    now_ntp_ms, ClientEvent, CommandOp, CommandResult, CommandUpdate, CursorSpeedPreset, Platform,
    Point2D, SkydiveCommand, SleepMode, TEXT_EVENT_INTERVAL_US,
};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Monotonic + NTP clock abstraction so timing-sensitive execution is deterministic in tests.
pub trait MonotonicClock: Send + Sync {
    fn now_mono_secs(&self) -> f64;
    fn now_mono_ms(&self) -> f64 {
        self.now_mono_secs() * 1_000.0
    }
    fn now_ntp_ms(&self) -> u64;
}

/// Default wall/monotonic clock backed by `std::time::Instant` and `skydive_protocol::now_ntp_ms`.
#[derive(Debug)]
pub struct SystemMonotonicClock {
    origin: Instant,
}

impl Default for SystemMonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemMonotonicClock {
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl MonotonicClock for SystemMonotonicClock {
    fn now_mono_secs(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    fn now_ntp_ms(&self) -> u64 {
        now_ntp_ms()
    }
}

/// Async sink receiving overlay/vector/canvas/ink commands from the action stream.
#[async_trait]
pub trait OverlaySink: Send + Sync {
    async fn handle_overlay(
        &self,
        command_id: &str,
        command: &SkydiveCommand,
    ) -> Result<(), InputError>;
}

/// Default no-op overlay sink used when `skydive-overlay` is not yet attached.
#[derive(Debug, Default)]
pub struct NoopOverlaySink;

#[async_trait]
impl OverlaySink for NoopOverlaySink {
    async fn handle_overlay(
        &self,
        _command_id: &str,
        _command: &SkydiveCommand,
    ) -> Result<(), InputError> {
        Ok(())
    }
}

/// Async job routed through the isolated `writes` stream so persistence never blocks input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WriteJob {
    pub id: String,
    pub kind: WriteJobKind,
    pub payload: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteJobKind {
    StateCheckpoint,
    VfsWrite,
    HistoryAppend,
    AttachmentStore,
}

/// Single-active streaming `LiveTyping` state machine.
#[derive(Debug, Clone, PartialEq)]
pub enum LiveTypingState {
    Idle,
    Active {
        command_id: String,
        field: String,
        buffer: String,
        capture_ntp_ms: Option<u64>,
        started_mono_ms: f64,
    },
}

/// Interactive `computer.confirm` ClickPacing gate state.
#[derive(Debug, Clone, PartialEq)]
pub enum ClickPacingState {
    Idle,
    Reviewing {
        command_id: String,
        at: Point2D,
        action: Option<String>,
        title: Option<String>,
        text: Option<String>,
        started_mono_ms: f64,
        timeout_ms: f64,
    },
    Continued {
        command_id: String,
    },
    Elapsed {
        command_id: String,
    },
    ReviewCancelled {
        command_id: String,
    },
}

/// Results emitted after executing a `computer.commands` batch.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchExecutionOutcome {
    pub batch_seq: u64,
    pub results: Vec<CommandResult>,
    pub nacks: Vec<ClientEvent>,
    pub held_modifiers: Vec<String>,
}

impl BatchExecutionOutcome {
    /// Builds `ClientEvent::ComputerCommandResults` when there are results to report.
    /// Interactive `confirm` commands intentionally omit standard `succeeded` results.
    pub fn to_command_results_event(&self, event_id: impl Into<String>) -> Option<ClientEvent> {
        if self.results.is_empty() {
            return None;
        }
        Some(ClientEvent::ComputerCommandResults {
            event_id: event_id.into(),
            results: self.results.clone(),
            held_modifiers: self.held_modifiers.clone(),
        })
    }
}

/// Configuration for `DualStreamExecutor`.
#[derive(Debug, Clone)]
pub struct ExecutorConfig {
    pub platform: Platform,
    pub cursor_preset: CursorSpeedPreset,
    pub sleep_mode: SleepMode,
    pub text_interval: Duration,
    pub animate_cursor_sleeps: bool,
    pub check_stale_context: bool,
}

impl Default for ExecutorConfig {
    fn default() -> Self {
        Self {
            platform: Platform::default(),
            cursor_preset: CursorSpeedPreset::Balanced,
            sleep_mode: SleepMode::ElapsedCredit,
            text_interval: Duration::from_micros(TEXT_EVENT_INTERVAL_US),
            animate_cursor_sleeps: true,
            check_stale_context: true,
        }
    }
}

/// Computes effective sleep duration after crediting elapsed latency when `SleepMode::ElapsedCredit` is active.
pub fn compute_effective_sleep_ms(
    requested_ms: f64,
    capture_mono_ms: Option<f64>,
    now_mono_ms: f64,
    mode: SleepMode,
) -> f64 {
    let req = if requested_ms.is_finite() {
        requested_ms.max(0.0)
    } else {
        0.0
    };
    match (mode, capture_mono_ms) {
        (SleepMode::ElapsedCredit, Some(cap_ms)) => {
            let elapsed = (now_mono_ms - cap_ms).max(0.0);
            (req - elapsed).max(0.0)
        }
        _ => req,
    }
}

/// Dual-stream executor isolating real-time `actions` execution from asynchronous `writes` persistence.
pub struct DualStreamExecutor {
    backend: Arc<dyn InputBackend>,
    interruption: Arc<InterruptionMonitor>,
    kinematics: CursorKinematics,
    overlay_sink: Arc<dyn OverlaySink>,
    clock: Arc<dyn MonotonicClock>,
    write_tx: mpsc::Sender<WriteJob>,
    config: ExecutorConfig,
    last_batch_seq: Mutex<Option<u64>>,
    live_typing: Mutex<LiveTypingState>,
    click_pacing: Mutex<ClickPacingState>,
    action_lock: tokio::sync::Mutex<()>,
    last_input: Mutex<Option<(Option<u64>, f64)>>,
}

impl DualStreamExecutor {
    pub fn new(
        backend: Arc<dyn InputBackend>,
        interruption: Arc<InterruptionMonitor>,
        kinematics: CursorKinematics,
        overlay_sink: Arc<dyn OverlaySink>,
        clock: Arc<dyn MonotonicClock>,
        write_tx: mpsc::Sender<WriteJob>,
        config: ExecutorConfig,
    ) -> Self {
        Self {
            backend,
            interruption,
            kinematics,
            overlay_sink,
            clock,
            write_tx,
            config,
            last_batch_seq: Mutex::new(None),
            live_typing: Mutex::new(LiveTypingState::Idle),
            click_pacing: Mutex::new(ClickPacingState::Idle),
            action_lock: tokio::sync::Mutex::new(()),
            last_input: Mutex::new(None),
        }
    }

    /// Convenience constructor returning the executor paired with the async write-stream receiver.
    pub fn with_write_channel(
        backend: Arc<dyn InputBackend>,
        interruption: Arc<InterruptionMonitor>,
        kinematics: CursorKinematics,
        overlay_sink: Arc<dyn OverlaySink>,
        clock: Arc<dyn MonotonicClock>,
        write_capacity: usize,
        config: ExecutorConfig,
    ) -> (Self, mpsc::Receiver<WriteJob>) {
        let (tx, rx) = mpsc::channel(write_capacity.max(1));
        let exec = Self::new(
            backend,
            interruption,
            kinematics,
            overlay_sink,
            clock,
            tx,
            config,
        );
        (exec, rx)
    }

    /// Enqueues a write job onto the isolated async `writes` stream without blocking the action stream.
    pub fn submit_write(&self, job: WriteJob) -> Result<(), InputError> {
        self.write_tx.try_send(job).map_err(|err| match err {
            mpsc::error::TrySendError::Full(_) => InputError::WriteQueueFull,
            mpsc::error::TrySendError::Closed(_) => InputError::WriteQueueClosed,
        })
    }

    pub fn last_batch_seq(&self) -> Option<u64> {
        *self.last_batch_seq.lock()
    }

    pub fn live_typing_state(&self) -> LiveTypingState {
        self.live_typing.lock().clone()
    }

    pub fn click_pacing_state(&self) -> ClickPacingState {
        self.click_pacing.lock().clone()
    }

    /// Approves an active `computer.confirm` review gate (e.g. user pressed Tab / Approve).
    pub fn approve_confirmation(&self) -> ClickPacingState {
        let now_ms = self.clock.now_mono_ms();
        let mut state = self.click_pacing.lock();
        if let ClickPacingState::Reviewing {
            command_id,
            started_mono_ms,
            timeout_ms,
            ..
        } = state.clone()
        {
            if (now_ms - started_mono_ms) >= timeout_ms {
                *state = ClickPacingState::Elapsed { command_id };
            } else {
                *state = ClickPacingState::Continued { command_id };
            }
        }
        state.clone()
    }

    /// Cancels an active `computer.confirm` review gate.
    pub fn cancel_confirmation(&self) -> ClickPacingState {
        let mut state = self.click_pacing.lock();
        if let ClickPacingState::Reviewing { command_id, .. } = state.clone() {
            *state = ClickPacingState::ReviewCancelled { command_id };
        }
        state.clone()
    }

    /// Polls `ClickPacing` timeout expiration against the monotonic clock.
    pub fn poll_confirmation(&self) -> ClickPacingState {
        let now_ms = self.clock.now_mono_ms();
        let mut state = self.click_pacing.lock();
        if let ClickPacingState::Reviewing {
            command_id,
            started_mono_ms,
            timeout_ms,
            ..
        } = state.clone()
        {
            if (now_ms - started_mono_ms) >= timeout_ms {
                *state = ClickPacingState::Elapsed { command_id };
            }
        }
        state.clone()
    }

    /// Strictly validates monotonically increasing `batch_seq` and executes all updates sequentially
    /// on the `actions` stream.
    pub async fn process_batch(
        &self,
        batch_seq: u64,
        updates: Vec<CommandUpdate>,
    ) -> Result<BatchExecutionOutcome, InputError> {
        let _guard = self.action_lock.lock().await;
        {
            let mut last = self.last_batch_seq.lock();
            if let Some(prev) = *last {
                if batch_seq <= prev {
                    return Err(InputError::OutOfOrderBatch {
                        received: batch_seq,
                        last: prev,
                    });
                }
            }
            *last = Some(batch_seq);
        }

        let mut results = Vec::new();
        let mut nacks = Vec::new();

        for update in updates {
            let changes = update.op == CommandOp::Ready
                && update.command.as_ref().is_some_and(|c| {
                    !c.is_overlay()
                        && !matches!(
                            c,
                            SkydiveCommand::Sleep { .. }
                                | SkydiveCommand::Inspect {}
                                | SkydiveCommand::Wait { .. }
                        )
                });
            let from = update.input_video_capture_ntp_ms;
            let (maybe_res, maybe_nack) = self.process_update_inner(update, None).await;
            if changes
                && maybe_res
                    .as_ref()
                    .is_some_and(|r| r.status == skydive_protocol::CommandStatus::Succeeded)
            {
                *self.last_input.lock() = Some((from, self.clock.now_mono_ms()));
            }
            if let Some(r) = maybe_res {
                results.push(r);
            }
            if let Some(n) = maybe_nack {
                nacks.push(n);
            }
        }

        Ok(BatchExecutionOutcome {
            batch_seq,
            results,
            nacks,
            held_modifiers: self.interruption.held_modifiers(),
        })
    }

    /// Executes a single command directly with optional explicit capture monotonic timestamp
    /// (useful for `elapsed_credit` sleep calibration).
    pub async fn execute_command_with_timing(
        &self,
        command_id: &str,
        command: &SkydiveCommand,
        capture_ntp_ms: Option<u64>,
        capture_mono_ms: Option<f64>,
    ) -> (Option<CommandResult>, Option<ClientEvent>) {
        let _guard = self.action_lock.lock().await;
        self.execute_ready_command(command_id, command, capture_ntp_ms, capture_mono_ms)
            .await
    }

    async fn process_update_inner(
        &self,
        update: CommandUpdate,
        explicit_capture_mono_ms: Option<f64>,
    ) -> (Option<CommandResult>, Option<ClientEvent>) {
        let cmd_id = update.command_id.clone();
        let cap_ntp = update.input_video_capture_ntp_ms;

        match update.op {
            CommandOp::Begin => self.handle_live_begin(&update).await,
            CommandOp::Delta => self.handle_live_delta(&update).await,
            CommandOp::Cancelled => {
                let ts = self.clock.now_mono_secs();
                let mut live = self.live_typing.lock();
                if matches!(
                    &*live,
                    LiveTypingState::Active { command_id, .. } if command_id == &cmd_id
                ) {
                    *live = LiveTypingState::Idle;
                }
                drop(live);
                let mut pacing = self.click_pacing.lock();
                if matches!(
                    &*pacing,
                    ClickPacingState::Reviewing { command_id, .. } if command_id == &cmd_id
                ) {
                    *pacing = ClickPacingState::ReviewCancelled {
                        command_id: cmd_id.clone(),
                    };
                }
                (Some(CommandResult::skipped(cmd_id, ts, "cancelled")), None)
            }
            CommandOp::Ready => {
                let active_match = {
                    let live = self.live_typing.lock();
                    match &*live {
                        LiveTypingState::Active {
                            command_id,
                            buffer,
                            started_mono_ms,
                            ..
                        } if command_id == &cmd_id => Some((buffer.clone(), *started_mono_ms)),
                        _ => None,
                    }
                };

                if let Some((typed_so_far, session_started_ms)) = active_match {
                    if self.is_interrupted_since(session_started_ms) {
                        *self.live_typing.lock() = LiveTypingState::Idle;
                        let _ = self.interruption.selective_release(self.backend.as_ref());
                        let nack = self.interruption.build_nack(
                            "user_interrupted",
                            Some(cmd_id.clone()),
                            "live typing aborted due to physical interruption",
                            self.clock.now_mono_ms(),
                            self.clock.now_ntp_ms(),
                        );
                        return (
                            Some(CommandResult::failed(
                                cmd_id,
                                self.clock.now_mono_secs(),
                                "interrupted",
                            )),
                            Some(nack.event),
                        );
                    }
                    let remaining = match &update.command {
                        Some(SkydiveCommand::Text { text }) => {
                            text.strip_prefix(&typed_so_far).unwrap_or("").to_string()
                        }
                        _ => String::new(),
                    };
                    if !remaining.is_empty() {
                        if let Some((res, nack)) = self
                            .type_text_paced_since(&cmd_id, &remaining, session_started_ms)
                            .await
                        {
                            *self.live_typing.lock() = LiveTypingState::Idle;
                            return (Some(res), Some(nack));
                        }
                    }
                    *self.live_typing.lock() = LiveTypingState::Idle;
                    return (
                        Some(CommandResult::succeeded(cmd_id, self.clock.now_mono_secs())),
                        None,
                    );
                }

                if let Some(cmd) = update.command {
                    self.execute_ready_command(&cmd_id, &cmd, cap_ntp, explicit_capture_mono_ms)
                        .await
                } else {
                    (
                        Some(CommandResult::failed(
                            cmd_id,
                            self.clock.now_mono_secs(),
                            "missing_command",
                        )),
                        None,
                    )
                }
            }
        }
    }

    async fn handle_live_begin(
        &self,
        update: &CommandUpdate,
    ) -> (Option<CommandResult>, Option<ClientEvent>) {
        let cmd_id = update.command_id.clone();
        let ts = self.clock.now_mono_secs();
        let is_text = update.command_type.as_deref() == Some("computer.text")
            || matches!(update.command, Some(SkydiveCommand::Text { .. }));

        if !is_text {
            // Non-text begin updates are acknowledged without error.
            return (None, None);
        }

        if self.interruption.has_held_inputs() {
            return (
                Some(CommandResult::failed(cmd_id, ts, "held_inputs_active")),
                None,
            );
        }

        if self.config.check_stale_context {
            if let Some(cap_ntp) = update.input_video_capture_ntp_ms {
                if self.interruption.is_stale_context(cap_ntp) {
                    let nack = self.interruption.build_nack(
                        "stale_context",
                        Some(cmd_id.clone()),
                        "live typing rejected due to prior physical interruption",
                        self.clock.now_mono_ms(),
                        self.clock.now_ntp_ms(),
                    );
                    return (
                        Some(CommandResult::skipped(cmd_id, ts, "stale_context")),
                        Some(nack.event),
                    );
                }
            }
        }

        let session_started_ms = self.clock.now_mono_ms();
        {
            let mut live = self.live_typing.lock();
            if let LiveTypingState::Active {
                command_id: existing,
                ..
            } = &*live
            {
                if existing != &cmd_id {
                    return (
                        Some(CommandResult::failed(cmd_id, ts, "live_typing_active")),
                        None,
                    );
                }
            }
            *live = LiveTypingState::Active {
                command_id: cmd_id.clone(),
                field: update.field.clone().unwrap_or_else(|| "text".to_string()),
                buffer: String::new(),
                capture_ntp_ms: update.input_video_capture_ntp_ms,
                started_mono_ms: session_started_ms,
            };
        }

        let initial_text = match (&update.command, &update.append) {
            (Some(SkydiveCommand::Text { text }), _) => text.clone(),
            (_, Some(chunk)) => chunk.clone(),
            _ => String::new(),
        };

        if !initial_text.is_empty() {
            if let Some((res, nack)) = self
                .type_text_paced_since(&cmd_id, &initial_text, session_started_ms)
                .await
            {
                *self.live_typing.lock() = LiveTypingState::Idle;
                return (Some(res), Some(nack));
            }
            let mut live = self.live_typing.lock();
            if let LiveTypingState::Active {
                command_id, buffer, ..
            } = &mut *live
            {
                if command_id == &cmd_id {
                    buffer.push_str(&initial_text);
                }
            }
        }

        (None, None)
    }

    async fn handle_live_delta(
        &self,
        update: &CommandUpdate,
    ) -> (Option<CommandResult>, Option<ClientEvent>) {
        let cmd_id = update.command_id.clone();
        let ts = self.clock.now_mono_secs();

        let session_started_ms = match &*self.live_typing.lock() {
            LiveTypingState::Active {
                command_id,
                started_mono_ms,
                ..
            } if command_id == &cmd_id => Some(*started_mono_ms),
            _ => None,
        };
        let Some(session_started_ms) = session_started_ms else {
            return (
                Some(CommandResult::failed(cmd_id, ts, "no_active_live_typing")),
                None,
            );
        };

        if self.is_interrupted_since(session_started_ms) {
            *self.live_typing.lock() = LiveTypingState::Idle;
            let _ = self.interruption.selective_release(self.backend.as_ref());
            let nack = self.interruption.build_nack(
                "user_interrupted",
                Some(cmd_id.clone()),
                "live typing aborted due to physical interruption",
                self.clock.now_mono_ms(),
                self.clock.now_ntp_ms(),
            );
            return (
                Some(CommandResult::failed(cmd_id, ts, "interrupted")),
                Some(nack.event),
            );
        }

        if let Some(chunk) = &update.append {
            if !chunk.is_empty() {
                if let Some((res, nack)) = self
                    .type_text_paced_since(&cmd_id, chunk, session_started_ms)
                    .await
                {
                    *self.live_typing.lock() = LiveTypingState::Idle;
                    return (Some(res), Some(nack));
                }
                let mut live = self.live_typing.lock();
                if let LiveTypingState::Active {
                    command_id, buffer, ..
                } = &mut *live
                {
                    if command_id == &cmd_id {
                        buffer.push_str(chunk);
                    }
                }
            }
        }

        (None, None)
    }

    fn is_interrupted_since(&self, started_mono_ms: f64) -> bool {
        if self.interruption.is_kill_switch_triggered() {
            return true;
        }
        self.interruption
            .last_any_interrupt_mono_ms()
            .is_some_and(|last| last >= started_mono_ms)
    }

    async fn type_text_paced(
        &self,
        command_id: &str,
        text: &str,
    ) -> Option<(CommandResult, ClientEvent)> {
        let started_mono_ms = self.clock.now_mono_ms();
        self.type_text_paced_since(command_id, text, started_mono_ms)
            .await
    }

    async fn type_text_paced_since(
        &self,
        command_id: &str,
        text: &str,
        started_mono_ms: f64,
    ) -> Option<(CommandResult, ClientEvent)> {
        let total_chars = text.chars().count();
        let native = self.backend.backend_kind() != crate::PointerBackendKind::Simulated;
        let short = native && total_chars <= 24;
        let mut deadline = tokio::time::Instant::now();
        for (idx, ch) in text.chars().enumerate() {
            if self.is_interrupted_since(started_mono_ms) {
                let _ = self.interruption.selective_release(self.backend.as_ref());
                let nack = self.interruption.build_nack(
                    "user_interrupted",
                    Some(command_id.to_string()),
                    "typing aborted due to physical interruption",
                    self.clock.now_mono_ms(),
                    self.clock.now_ntp_ms(),
                );
                return Some((
                    CommandResult::failed(command_id, self.clock.now_mono_secs(), "interrupted"),
                    nack.event,
                ));
            }
            if let Err(err) = self.backend.type_char(ch) {
                let nack = self.interruption.build_nack(
                    "backend_error",
                    Some(command_id.to_string()),
                    err.to_string(),
                    self.clock.now_mono_ms(),
                    self.clock.now_ntp_ms(),
                );
                return Some((
                    CommandResult::failed(command_id, self.clock.now_mono_secs(), "backend_error"),
                    nack.event,
                ));
            }
            if idx + 1 < total_chars && !self.config.text_interval.is_zero() {
                // Absolute deadlines prevent a timer tick from accumulating per key.
                let interval = if short {
                    Duration::from_millis(if ch.is_ascii_punctuation() { 36 } else { 24 })
                } else if native {
                    Duration::from_millis(2)
                } else {
                    self.config.text_interval
                };
                deadline += interval;
                if deadline > tokio::time::Instant::now() {
                    tokio::time::sleep_until(deadline).await;
                } else if idx % 16 == 15 {
                    tokio::task::yield_now().await;
                }
            }
        }
        None
    }

    async fn paced_click(
        &self,
        button: skydive_protocol::MouseButton,
        count: u32,
    ) -> Result<(), InputError> {
        for i in 0..count {
            if i > 0 {
                tokio::time::sleep(Duration::from_millis(78)).await;
            }
            self.backend.mouse_down(button)?;
            self.interruption.record_agent_button_down(button);
            tokio::time::sleep(Duration::from_millis(48)).await;
            self.backend.mouse_up(button)?;
            self.interruption.record_agent_button_up(button);
        }
        Ok(())
    }

    async fn execute_ready_command(
        &self,
        command_id: &str,
        command: &SkydiveCommand,
        capture_ntp_ms: Option<u64>,
        explicit_capture_mono_ms: Option<f64>,
    ) -> (Option<CommandResult>, Option<ClientEvent>) {
        let is_safety_bypass = matches!(
            command,
            SkydiveCommand::Release {}
                | SkydiveCommand::Stop {}
                | SkydiveCommand::Hangup {}
                | SkydiveCommand::CancelConfirmation {}
        );

        // Held-input safety guard: forbid text, hotkey, confirm while keys/buttons are held.
        if command.forbids_held_inputs() && self.interruption.has_held_inputs() {
            return (
                Some(CommandResult::failed(
                    command_id,
                    self.clock.now_mono_secs(),
                    "held_inputs_active",
                )),
                None,
            );
        }

        if !is_safety_bypass && self.interruption.is_kill_switch_triggered() {
            let nack = self.interruption.build_nack(
                "kill_switch",
                Some(command_id.to_string()),
                "double-escape kill switch active",
                self.clock.now_mono_ms(),
                self.clock.now_ntp_ms(),
            );
            return (
                Some(CommandResult::skipped(
                    command_id,
                    self.clock.now_mono_secs(),
                    "kill_switch",
                )),
                Some(nack.event),
            );
        }

        if !is_safety_bypass && self.config.check_stale_context {
            if let Some(cap_ntp) = capture_ntp_ms {
                if self.interruption.is_stale_context(cap_ntp) {
                    let nack = self.interruption.build_nack(
                        "stale_context",
                        Some(command_id.to_string()),
                        "command capture predates most recent user interruption",
                        self.clock.now_mono_ms(),
                        self.clock.now_ntp_ms(),
                    );
                    return (
                        Some(CommandResult::skipped(
                            command_id,
                            self.clock.now_mono_secs(),
                            "stale_context",
                        )),
                        Some(nack.event),
                    );
                }
            }
        }

        if command.is_overlay() {
            return match self.overlay_sink.handle_overlay(command_id, command).await {
                Ok(()) => (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                ),
                Err(err) => {
                    tracing::warn!(%command_id, error = %err, "overlay command failed");
                    (
                        Some(CommandResult::failed(
                            command_id,
                            self.clock.now_mono_secs(),
                            "overlay_error",
                        )),
                        None,
                    )
                }
            };
        }

        let started_mono_ms = self.clock.now_mono_ms();

        match command {
            SkydiveCommand::Move { x, y, speed } => {
                let (cx, cy) = self.backend.cursor_pos();
                let tx = x.resolve(cx);
                let ty = y.resolve(cy);
                let steps = self.kinematics.plan_move_path(
                    [cx, cy],
                    [tx, ty],
                    self.config.cursor_preset,
                    *speed,
                );
                let origin = tokio::time::Instant::now();
                for step in steps {
                    if self.is_interrupted_since(started_mono_ms) {
                        let _ = self.interruption.selective_release(self.backend.as_ref());
                        let nack = self.interruption.build_nack(
                            "user_interrupted",
                            Some(command_id.to_string()),
                            "move interrupted",
                            self.clock.now_mono_ms(),
                            self.clock.now_ntp_ms(),
                        );
                        return (
                            Some(CommandResult::failed(
                                command_id,
                                self.clock.now_mono_secs(),
                                "interrupted",
                            )),
                            Some(nack.event),
                        );
                    }
                    if self.config.animate_cursor_sleeps && step.offset > origin.elapsed() {
                        tokio::time::sleep_until(origin + step.offset).await;
                    }
                    if let Err(err) = self.backend.move_pointer(step.x, step.y) {
                        return (Some(self.backend_err_result(command_id, err)), None);
                    }
                }
                (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                )
            }
            SkydiveCommand::Angle { degrees } => match self.backend.rotate_angle(*degrees) {
                Ok(()) => (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                ),
                Err(err) => (Some(self.backend_err_result(command_id, err)), None),
            },
            SkydiveCommand::Click { button, count } => {
                if !(1..=3).contains(count) {
                    return (
                        Some(CommandResult::failed(
                            command_id,
                            self.clock.now_mono_secs(),
                            "invalid_click_count",
                        )),
                        None,
                    );
                }
                let result = if self.backend.backend_kind() == crate::PointerBackendKind::Simulated
                {
                    self.backend.click(*button, *count)
                } else {
                    self.paced_click(*button, *count).await
                };
                match result {
                    Ok(()) => (
                        Some(CommandResult::succeeded(
                            command_id,
                            self.clock.now_mono_secs(),
                        )),
                        None,
                    ),
                    Err(err) => (Some(self.backend_err_result(command_id, err)), None),
                }
            }
            SkydiveCommand::Drag {
                button,
                from,
                to,
                speed,
            } => {
                let cursor = self.backend.cursor_pos();
                let start = from.unwrap_or([cursor.0, cursor.1]);
                let end = to.unwrap_or(start);
                let plan = self.kinematics.plan_drag_path(start, end, *button, *speed);
                if let Err(err) = self.backend.move_pointer(start[0], start[1]) {
                    return (Some(self.backend_err_result(command_id, err)), None);
                }
                if let Err(err) = self.backend.mouse_down(plan.button) {
                    return (Some(self.backend_err_result(command_id, err)), None);
                }
                self.interruption.record_agent_button_down(plan.button);

                let origin = tokio::time::Instant::now();
                for step in plan.steps {
                    if self.is_interrupted_since(started_mono_ms) {
                        let _ = self.interruption.selective_release(self.backend.as_ref());
                        let nack = self.interruption.build_nack(
                            "user_interrupted",
                            Some(command_id.to_string()),
                            "drag interrupted",
                            self.clock.now_mono_ms(),
                            self.clock.now_ntp_ms(),
                        );
                        return (
                            Some(CommandResult::failed(
                                command_id,
                                self.clock.now_mono_secs(),
                                "interrupted",
                            )),
                            Some(nack.event),
                        );
                    }
                    if self.config.animate_cursor_sleeps && step.offset > origin.elapsed() {
                        tokio::time::sleep_until(origin + step.offset).await;
                    }
                    if let Err(err) = self.backend.move_pointer(step.x, step.y) {
                        let _ = self.interruption.selective_release(self.backend.as_ref());
                        return (Some(self.backend_err_result(command_id, err)), None);
                    }
                }

                let up_res = self.backend.mouse_up(plan.button);
                self.interruption.record_agent_button_up(plan.button);
                match up_res {
                    Ok(()) => (
                        Some(CommandResult::succeeded(
                            command_id,
                            self.clock.now_mono_secs(),
                        )),
                        None,
                    ),
                    Err(err) => (Some(self.backend_err_result(command_id, err)), None),
                }
            }
            SkydiveCommand::Scroll { dx, dy } => match self.backend.scroll(*dx, *dy) {
                Ok(()) => (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                ),
                Err(err) => (Some(self.backend_err_result(command_id, err)), None),
            },
            SkydiveCommand::Press { key, character } => {
                if let Some(k) = key {
                    if let Err(err) = self.backend.press_key(k) {
                        return (Some(self.backend_err_result(command_id, err)), None);
                    }
                }
                if let Some(ch_str) = character {
                    if let Some((res, nack)) = self.type_text_paced(command_id, ch_str).await {
                        return (Some(res), Some(nack));
                    }
                }
                (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                )
            }
            SkydiveCommand::Hold { key, button } => {
                if let Some(k) = key {
                    if let Err(err) = self.backend.key_down(k) {
                        return (Some(self.backend_err_result(command_id, err)), None);
                    }
                    self.interruption.record_agent_key_down(k);
                }
                if let Some(b) = button {
                    if let Err(err) = self.backend.mouse_down(*b) {
                        return (Some(self.backend_err_result(command_id, err)), None);
                    }
                    self.interruption.record_agent_button_down(*b);
                }
                (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                )
            }
            SkydiveCommand::Hotkey { name } => {
                let chord = resolve_hotkey(name, self.config.platform);
                let Some(keys) = chord else {
                    return (
                        Some(CommandResult::failed(
                            command_id,
                            self.clock.now_mono_secs(),
                            "unknown_hotkey",
                        )),
                        None,
                    );
                };

                let mut pressed = Vec::with_capacity(keys.len());
                let mut err_opt = None;
                for k in &keys {
                    if let Err(err) = self.backend.key_down(k) {
                        err_opt = Some(err);
                        break;
                    }
                    self.interruption.record_agent_key_down(k);
                    pressed.push(k.clone());
                }
                for k in pressed.into_iter().rev() {
                    match self.backend.key_up(&k) {
                        Ok(()) => self.interruption.record_agent_key_up(&k),
                        Err(e) => {
                            err_opt.get_or_insert(e);
                        }
                    }
                }
                match err_opt {
                    None => (
                        Some(CommandResult::succeeded(
                            command_id,
                            self.clock.now_mono_secs(),
                        )),
                        None,
                    ),
                    Some(err) => (Some(self.backend_err_result(command_id, err)), None),
                }
            }
            SkydiveCommand::Text { text } => {
                if let Some((res, nack)) = self.type_text_paced(command_id, text).await {
                    return (Some(res), Some(nack));
                }
                (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                )
            }
            SkydiveCommand::Release {} => {
                match self.interruption.selective_release(self.backend.as_ref()) {
                    Ok(_) => (
                        Some(CommandResult::succeeded(
                            command_id,
                            self.clock.now_mono_secs(),
                        )),
                        None,
                    ),
                    Err(err) => (Some(self.backend_err_result(command_id, err)), None),
                }
            }
            SkydiveCommand::Sleep { ms } => {
                let requested_ms = ms.unwrap_or(0.0);
                // Only elapsed time after the preceding input on this frame may count.
                let cap_mono = explicit_capture_mono_ms.or_else(|| {
                    self.last_input
                        .lock()
                        .take()
                        .filter(|(frame, _)| *frame == capture_ntp_ms)
                        .map(|(_, at)| at)
                });
                let effective_ms = compute_effective_sleep_ms(
                    requested_ms,
                    cap_mono,
                    self.clock.now_mono_ms(),
                    self.config.sleep_mode,
                );
                if effective_ms > 0.0 {
                    tokio::time::sleep(Duration::from_secs_f64(effective_ms / 1_000.0)).await;
                }
                let mut res = CommandResult::succeeded(command_id, self.clock.now_mono_secs());
                res.output = Some(json!({
                    "requested_ms": requested_ms,
                    "effective_ms": effective_ms,
                    "sleep_mode": self.config.sleep_mode,
                }));
                (Some(res), None)
            }
            SkydiveCommand::Wait { timestamp } => {
                let remaining_secs = (*timestamp - self.clock.now_mono_secs()).max(0.0);
                if remaining_secs > 0.0 {
                    tokio::time::sleep(Duration::from_secs_f64(remaining_secs)).await;
                }
                (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                )
            }
            SkydiveCommand::Confirm {
                ms,
                at,
                action,
                title,
                text,
            } => {
                *self.click_pacing.lock() = ClickPacingState::Reviewing {
                    command_id: command_id.to_string(),
                    at: *at,
                    action: action.clone(),
                    title: title.clone(),
                    text: text.clone(),
                    started_mono_ms: self.clock.now_mono_ms(),
                    timeout_ms: ms.max(0.0),
                };
                // Per observed Skydive wire rule, interactive `confirm` does NOT emit a standard `succeeded` result.
                (None, None)
            }
            SkydiveCommand::CancelConfirmation {} => {
                let mut pacing = self.click_pacing.lock();
                if let ClickPacingState::Reviewing { command_id: id, .. } = pacing.clone() {
                    *pacing = ClickPacingState::ReviewCancelled { command_id: id };
                }
                (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                )
            }
            SkydiveCommand::Stop {} => {
                let _ = self.interruption.selective_release(self.backend.as_ref());
                *self.live_typing.lock() = LiveTypingState::Idle;
                let mut pacing = self.click_pacing.lock();
                if let ClickPacingState::Reviewing { command_id: id, .. } = pacing.clone() {
                    *pacing = ClickPacingState::ReviewCancelled { command_id: id };
                }
                (
                    Some(CommandResult::succeeded(
                        command_id,
                        self.clock.now_mono_secs(),
                    )),
                    None,
                )
            }
            SkydiveCommand::Hangup {} => {
                let _ = self.interruption.selective_release(self.backend.as_ref());
                *self.live_typing.lock() = LiveTypingState::Idle;
                let mut res = CommandResult::succeeded(command_id, self.clock.now_mono_secs());
                res.output = Some(json!({ "hangup": true }));
                (Some(res), None)
            }
            SkydiveCommand::Inspect {} => {
                let mut res = CommandResult::succeeded(command_id, self.clock.now_mono_secs());
                res.output = Some(json!({ "inspect": true }));
                (Some(res), None)
            }
            SkydiveCommand::TaskActivate { .. }
            | SkydiveCommand::TaskDismiss { .. }
            | SkydiveCommand::TaskFinish { .. } => (
                Some(CommandResult::succeeded(
                    command_id,
                    self.clock.now_mono_secs(),
                )),
                None,
            ),
            // Overlay variants are handled earlier via `command.is_overlay()`.
            _ => (
                Some(CommandResult::succeeded(
                    command_id,
                    self.clock.now_mono_secs(),
                )),
                None,
            ),
        }
    }

    fn backend_err_result(&self, command_id: &str, err: InputError) -> CommandResult {
        tracing::warn!(%command_id, error = %err, "input backend error");
        let code = match err {
            InputError::UnknownKey(_) => "unknown_key",
            InputError::UnknownHotkey(_) => "unknown_hotkey",
            _ => "backend_error",
        };
        CommandResult::failed(command_id, self.clock.now_mono_secs(), code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::SimulatedInputBackend;
    use crate::interruption::InterruptChannel;
    use skydive_protocol::{CommandStatus, CoordAxis};
    use std::sync::atomic::{AtomicU64, Ordering};

    struct FakeClock {
        mono_ms: AtomicU64,
        ntp_ms: AtomicU64,
    }

    impl FakeClock {
        fn new(mono_ms: u64, ntp_ms: u64) -> Self {
            Self {
                mono_ms: AtomicU64::new(mono_ms),
                ntp_ms: AtomicU64::new(ntp_ms),
            }
        }

        fn advance_ms(&self, delta: u64) {
            self.mono_ms.fetch_add(delta, Ordering::AcqRel);
            self.ntp_ms.fetch_add(delta, Ordering::AcqRel);
        }
    }

    impl MonotonicClock for FakeClock {
        fn now_mono_secs(&self) -> f64 {
            self.mono_ms.load(Ordering::Acquire) as f64 / 1_000.0
        }
        fn now_ntp_ms(&self) -> u64 {
            self.ntp_ms.load(Ordering::Acquire)
        }
    }

    fn make_executor(
        clock: Arc<FakeClock>,
        sleep_mode: SleepMode,
    ) -> (
        DualStreamExecutor,
        Arc<SimulatedInputBackend>,
        Arc<InterruptionMonitor>,
        mpsc::Receiver<WriteJob>,
    ) {
        let backend = Arc::new(SimulatedInputBackend::new());
        let interruption = Arc::new(InterruptionMonitor::new());
        let mut cfg = ExecutorConfig::default();
        cfg.platform = Platform::Windows;
        cfg.sleep_mode = sleep_mode;
        cfg.cursor_preset = CursorSpeedPreset::Fast;
        cfg.text_interval = Duration::ZERO;
        cfg.animate_cursor_sleeps = false;

        let (exec, rx) = DualStreamExecutor::with_write_channel(
            backend.clone(),
            interruption.clone(),
            CursorKinematics::default(),
            Arc::new(NoopOverlaySink),
            clock,
            8,
            cfg,
        );
        (exec, backend, interruption, rx)
    }

    #[tokio::test]
    async fn batch_seq_enforces_monotonic_ordering_and_writes_stay_non_blocking() {
        let clock = Arc::new(FakeClock::new(1_000, 10_000));
        let (exec, backend, _int, mut rx) = make_executor(clock, SleepMode::ElapsedCredit);

        // Enqueue a write job on the isolated write stream.
        exec.submit_write(WriteJob {
            id: "w1".into(),
            kind: WriteJobKind::StateCheckpoint,
            payload: json!({ "rev": 1 }),
        })
        .unwrap();

        let batch1 = exec
            .process_batch(
                10,
                vec![CommandUpdate {
                    op: CommandOp::Ready,
                    command_id: "c1".into(),
                    input_video_capture_ntp_ms: None,
                    command: Some(SkydiveCommand::Move {
                        x: CoordAxis::Absolute(50.0),
                        y: CoordAxis::Absolute(60.0),
                        speed: None,
                    }),
                    command_type: None,
                    preview: None,
                    field: None,
                    append: None,
                }],
            )
            .await
            .unwrap();
        assert_eq!(batch1.results[0].status, CommandStatus::Succeeded);
        assert_eq!(batch1.results[0].timestamp, 1.0);
        assert_eq!(backend.cursor_pos(), (50.0, 60.0));

        // Duplicate and decreasing batch_seq are strictly rejected.
        let dup_err = exec.process_batch(10, vec![]).await.unwrap_err();
        assert!(matches!(
            dup_err,
            InputError::OutOfOrderBatch {
                received: 10,
                last: 10
            }
        ));
        let old_err = exec.process_batch(9, vec![]).await.unwrap_err();
        assert!(matches!(
            old_err,
            InputError::OutOfOrderBatch {
                received: 9,
                last: 10
            }
        ));

        // Write job was buffered asynchronously without blocking actions.
        let job = rx.try_recv().unwrap();
        assert_eq!(job.id, "w1");
    }

    #[tokio::test]
    async fn live_typing_enforces_single_active_session_and_supports_cancel() {
        let clock = Arc::new(FakeClock::new(2_000, 20_000));
        let (exec, backend, _int, _rx) = make_executor(clock, SleepMode::ElapsedCredit);

        let outcome = exec
            .process_batch(
                1,
                vec![
                    CommandUpdate {
                        op: CommandOp::Begin,
                        command_id: "lt1".into(),
                        input_video_capture_ntp_ms: Some(20_000),
                        command: None,
                        command_type: Some("computer.text".into()),
                        preview: None,
                        field: Some("text".into()),
                        append: Some("hel".into()),
                    },
                    // Overlapping LiveTyping session must be rejected.
                    CommandUpdate {
                        op: CommandOp::Begin,
                        command_id: "lt2".into(),
                        input_video_capture_ntp_ms: Some(20_000),
                        command: None,
                        command_type: Some("computer.text".into()),
                        preview: None,
                        field: Some("text".into()),
                        append: Some("nope".into()),
                    },
                    CommandUpdate {
                        op: CommandOp::Delta,
                        command_id: "lt1".into(),
                        input_video_capture_ntp_ms: None,
                        command: None,
                        command_type: Some("computer.text".into()),
                        preview: None,
                        field: Some("text".into()),
                        append: Some("lo".into()),
                    },
                    CommandUpdate {
                        op: CommandOp::Ready,
                        command_id: "lt1".into(),
                        input_video_capture_ntp_ms: None,
                        command: Some(SkydiveCommand::Text {
                            text: "hello".into(),
                        }),
                        command_type: Some("computer.text".into()),
                        preview: None,
                        field: None,
                        append: None,
                    },
                ],
            )
            .await
            .unwrap();

        assert_eq!(backend.typed_text(), "hello");
        assert_eq!(outcome.results.len(), 2);
        assert_eq!(outcome.results[0].command_id, "lt2");
        assert_eq!(outcome.results[0].status, CommandStatus::Failed);
        assert_eq!(
            outcome.results[0].code.as_deref(),
            Some("live_typing_active")
        );
        assert_eq!(outcome.results[1].command_id, "lt1");
        assert_eq!(outcome.results[1].status, CommandStatus::Succeeded);
        assert_eq!(exec.live_typing_state(), LiveTypingState::Idle);

        // Cancel cleanly returns to Idle.
        let cancel_out = exec
            .process_batch(
                2,
                vec![
                    CommandUpdate {
                        op: CommandOp::Begin,
                        command_id: "lt3".into(),
                        input_video_capture_ntp_ms: None,
                        command: None,
                        command_type: Some("computer.text".into()),
                        preview: None,
                        field: None,
                        append: Some("x".into()),
                    },
                    CommandUpdate {
                        op: CommandOp::Cancelled,
                        command_id: "lt3".into(),
                        input_video_capture_ntp_ms: None,
                        command: None,
                        command_type: Some("computer.text".into()),
                        preview: None,
                        field: None,
                        append: None,
                    },
                ],
            )
            .await
            .unwrap();
        assert_eq!(cancel_out.results[0].status, CommandStatus::Skipped);
        assert_eq!(cancel_out.results[0].code.as_deref(), Some("cancelled"));
        assert_eq!(exec.live_typing_state(), LiveTypingState::Idle);
    }

    #[tokio::test]
    async fn click_pacing_omits_succeeded_result_and_tracks_all_states() {
        let clock = Arc::new(FakeClock::new(5_000, 50_000));
        let (exec, _backend, _int, _rx) = make_executor(clock.clone(), SleepMode::ElapsedCredit);

        // Confirm enters Reviewing and emits NO standard succeeded result.
        let (res, nack) = exec
            .execute_command_with_timing(
                "cf1",
                &SkydiveCommand::Confirm {
                    ms: 1000.0,
                    at: [100.0, 200.0],
                    action: Some("click".into()),
                    title: Some("Confirm".into()),
                    text: Some("Submit form?".into()),
                },
                None,
                None,
            )
            .await;
        assert!(res.is_none());
        assert!(nack.is_none());
        assert!(matches!(
            exec.click_pacing_state(),
            ClickPacingState::Reviewing { ref command_id, .. } if command_id == "cf1"
        ));

        // Approve transitions to Continued.
        assert_eq!(
            exec.approve_confirmation(),
            ClickPacingState::Continued {
                command_id: "cf1".into()
            }
        );

        // Second confirm -> Cancel transitions to ReviewCancelled.
        let _ = exec
            .execute_command_with_timing(
                "cf2",
                &SkydiveCommand::Confirm {
                    ms: 1000.0,
                    at: [10.0, 20.0],
                    action: None,
                    title: None,
                    text: None,
                },
                None,
                None,
            )
            .await;
        let (cancel_res, _) = exec
            .execute_command_with_timing(
                "cf2_cancel",
                &SkydiveCommand::CancelConfirmation {},
                None,
                None,
            )
            .await;
        assert_eq!(cancel_res.unwrap().status, CommandStatus::Succeeded);
        assert_eq!(
            exec.click_pacing_state(),
            ClickPacingState::ReviewCancelled {
                command_id: "cf2".into()
            }
        );

        // Third confirm -> timeout transitions to Elapsed.
        let _ = exec
            .execute_command_with_timing(
                "cf3",
                &SkydiveCommand::Confirm {
                    ms: 500.0,
                    at: [50.0, 50.0],
                    action: None,
                    title: None,
                    text: None,
                },
                None,
                None,
            )
            .await;
        clock.advance_ms(500);
        assert_eq!(
            exec.poll_confirmation(),
            ClickPacingState::Elapsed {
                command_id: "cf3".into()
            }
        );
    }

    #[tokio::test]
    async fn elapsed_credit_sleep_deducts_latency() {
        assert_eq!(
            compute_effective_sleep_ms(200.0, Some(1000.0), 1150.0, SleepMode::ElapsedCredit),
            50.0
        );
        assert_eq!(
            compute_effective_sleep_ms(200.0, Some(1000.0), 1300.0, SleepMode::ElapsedCredit),
            0.0
        );
        assert_eq!(
            compute_effective_sleep_ms(200.0, Some(1000.0), 1150.0, SleepMode::Relative),
            200.0
        );

        let clock = Arc::new(FakeClock::new(1_200, 12_000));
        let (exec, _backend, _int, _rx) = make_executor(clock, SleepMode::ElapsedCredit);
        let (res, _) = exec
            .execute_command_with_timing(
                "sl1",
                &SkydiveCommand::Sleep { ms: Some(250.0) },
                None,
                Some(900.0), // 300 ms already elapsed -> 0 ms remaining sleep
            )
            .await;
        let r = res.unwrap();
        assert_eq!(r.status, CommandStatus::Succeeded);
        let out = r.output.unwrap();
        assert_eq!(out["effective_ms"], json!(0.0));
    }

    #[tokio::test]
    async fn held_inputs_forbid_text_hotkey_and_confirm() {
        let clock = Arc::new(FakeClock::new(1_000, 10_000));
        let (exec, backend, interruption, _rx) = make_executor(clock, SleepMode::ElapsedCredit);

        let (hold_res, _) = exec
            .execute_command_with_timing(
                "h1",
                &SkydiveCommand::Hold {
                    key: Some("shift".into()),
                    button: None,
                },
                None,
                None,
            )
            .await;
        assert_eq!(hold_res.unwrap().status, CommandStatus::Succeeded);
        assert!(interruption.has_held_inputs());

        for (id, cmd) in [
            ("t1", SkydiveCommand::Text { text: "abc".into() }),
            (
                "hk1",
                SkydiveCommand::Hotkey {
                    name: "copy".into(),
                },
            ),
            (
                "cf1",
                SkydiveCommand::Confirm {
                    ms: 100.0,
                    at: [1.0, 2.0],
                    action: None,
                    title: None,
                    text: None,
                },
            ),
        ] {
            let (res, _) = exec.execute_command_with_timing(id, &cmd, None, None).await;
            let r = res.unwrap();
            assert_eq!(r.status, CommandStatus::Failed);
            assert_eq!(r.code.as_deref(), Some("held_inputs_active"));
        }

        // Release clears held state and allows text again.
        let (rel_res, _) = exec
            .execute_command_with_timing("r1", &SkydiveCommand::Release {}, None, None)
            .await;
        assert_eq!(rel_res.unwrap().status, CommandStatus::Succeeded);
        assert!(!interruption.has_held_inputs());

        let (t2_res, _) = exec
            .execute_command_with_timing(
                "t2",
                &SkydiveCommand::Text { text: "ok".into() },
                None,
                None,
            )
            .await;
        assert_eq!(t2_res.unwrap().status, CommandStatus::Succeeded);
        assert_eq!(backend.typed_text(), "ok");
    }

    #[tokio::test]
    async fn stale_context_skips_command_and_emits_nack() {
        let clock = Arc::new(FakeClock::new(1_000, 10_000));
        let (exec, backend, interruption, _rx) = make_executor(clock, SleepMode::ElapsedCredit);
        interruption.record_physical_event(InterruptChannel::Pointer, 0, 950.0, 9_950);

        let (res, nack) = exec
            .execute_command_with_timing(
                "mv_stale",
                &SkydiveCommand::Move {
                    x: CoordAxis::Absolute(500.0),
                    y: CoordAxis::Absolute(500.0),
                    speed: None,
                },
                Some(9_900),
                None,
            )
            .await;
        let r = res.unwrap();
        assert_eq!(r.status, CommandStatus::Skipped);
        assert_eq!(r.code.as_deref(), Some("stale_context"));
        assert!(matches!(nack, Some(ClientEvent::ComputerInputNack { .. })));
        assert_eq!(backend.cursor_pos(), (0.0, 0.0));
    }

    #[tokio::test]
    async fn live_typing_aborts_immediately_on_physical_interruption_between_chunks() {
        let clock = Arc::new(FakeClock::new(3_000, 30_000));
        let (exec, backend, interruption, _rx) =
            make_executor(clock.clone(), SleepMode::ElapsedCredit);

        exec.process_batch(
            1,
            vec![CommandUpdate {
                op: CommandOp::Begin,
                command_id: "lt_int".into(),
                input_video_capture_ntp_ms: Some(30_000),
                command: None,
                command_type: Some("computer.text".into()),
                preview: None,
                field: Some("text".into()),
                append: Some("ab".into()),
            }],
        )
        .await
        .unwrap();

        clock.advance_ms(50);
        interruption.record_physical_event(InterruptChannel::Keyboard, 0, 3_050.0, 30_050);
        clock.advance_ms(20);

        let outcome = exec
            .process_batch(
                2,
                vec![CommandUpdate {
                    op: CommandOp::Delta,
                    command_id: "lt_int".into(),
                    input_video_capture_ntp_ms: None,
                    command: None,
                    command_type: Some("computer.text".into()),
                    preview: None,
                    field: Some("text".into()),
                    append: Some("cd".into()),
                }],
            )
            .await
            .unwrap();

        assert_eq!(backend.typed_text(), "ab");
        assert_eq!(exec.live_typing_state(), LiveTypingState::Idle);
        assert_eq!(outcome.results[0].status, CommandStatus::Failed);
        assert_eq!(outcome.results[0].code.as_deref(), Some("interrupted"));
        assert_eq!(outcome.nacks.len(), 1);
    }

    #[tokio::test]
    async fn win_and_combo_hotkeys_are_atomic() {
        use crate::InputEventRecord::{KeyDown, KeyUp};
        let (exec, backend, monitor, _) =
            make_executor(Arc::new(FakeClock::new(1, 2)), SleepMode::Relative);
        for (dsl, keys) in [
            ("hotkey win", vec!["win"]),
            ("hotkey Windows", vec!["win"]),
            ("hotkey win r", vec!["win", "r"]),
            ("press CTRL+L", vec!["ctrl", "l"]),
            ("hotkey ctrl + shift + t", vec!["ctrl", "shift", "t"]),
            ("hotkey next_tab", vec!["ctrl", "tab"]),
        ] {
            let cmd = skydive_protocol::parse_command_line(dsl).unwrap();
            let (result, _) = exec
                .execute_command_with_timing(dsl, &cmd, None, None)
                .await;
            assert_eq!(result.unwrap().status, CommandStatus::Succeeded, "{dsl}");
            let want: Vec<_> = keys
                .iter()
                .map(|k| KeyDown { key: k.to_string() })
                .chain(keys.iter().rev().map(|k| KeyUp { key: k.to_string() }))
                .collect();
            assert_eq!(backend.take_events(), want, "{dsl}");
            assert!(backend.held_keys().is_empty() && !monitor.has_held_inputs());
        }
        for name in ["win+nonsense", "ctrl+", "win+win"] {
            let (r, _) = exec
                .execute_command_with_timing(
                    "bad",
                    &SkydiveCommand::Hotkey { name: name.into() },
                    None,
                    None,
                )
                .await;
            assert_eq!(r.unwrap().status, CommandStatus::Failed);
            assert!(backend.take_events().is_empty());
        }
    }
}
