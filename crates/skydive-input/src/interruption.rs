use crate::backend::{is_modifier_key, normalize_key_name, InputBackend};
use crate::InputError;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use skydive_protocol::{ClientEvent, MouseButton, SKYDIVE_INPUT_MAGIC};
use uuid::Uuid;

/// Default quiet periods (ms) per physical interruption channel.
pub const DEFAULT_POINTER_QUIET_MS: f64 = 400.0;
pub const DEFAULT_KEYBOARD_QUIET_MS: f64 = 600.0;
pub const DEFAULT_CLICK_QUIET_MS: f64 = 500.0;
/// Default double-Escape kill-switch window (ms).
pub const DEFAULT_DOUBLE_ESCAPE_WINDOW_MS: f64 = 1_000.0;

/// Returns true if an OS input event carries `SKYDIVE_INPUT_MAGIC` and therefore
/// originated from the AI agent rather than a physical human input device.
#[inline]
pub fn is_agent_event(dw_extra_info: usize) -> bool {
    // Windows may truncate injected mouse tags to a DWORD before delivering WH_MOUSE_LL.
    dw_extra_info == SKYDIVE_INPUT_MAGIC || dw_extra_info == SKYDIVE_INPUT_MAGIC as u32 as usize
}

/// Independent physical user interruption channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptChannel {
    Pointer,
    Keyboard,
    Click,
}

/// Helper tracking double-`Escape` presses within a configurable window (default `1000 ms`).
#[derive(Debug, Clone)]
pub struct DoubleEscapeDetector {
    window_ms: f64,
    last_escape_mono_ms: Option<f64>,
}

impl Default for DoubleEscapeDetector {
    fn default() -> Self {
        Self::new(DEFAULT_DOUBLE_ESCAPE_WINDOW_MS)
    }
}

impl DoubleEscapeDetector {
    pub fn new(window_ms: f64) -> Self {
        Self {
            window_ms: window_ms.max(0.0),
            last_escape_mono_ms: None,
        }
    }

    pub fn window_ms(&self) -> f64 {
        self.window_ms
    }

    /// Registers a physical Escape press at `now_mono_ms`.
    /// Returns `true` if a second Escape arrived within the kill-switch window.
    pub fn register_escape_at(&mut self, now_mono_ms: f64) -> bool {
        if let Some(prev) = self.last_escape_mono_ms {
            if now_mono_ms >= prev && (now_mono_ms - prev) <= self.window_ms {
                self.last_escape_mono_ms = None;
                return true;
            }
        }
        self.last_escape_mono_ms = Some(now_mono_ms);
        false
    }

    pub fn reset(&mut self) {
        self.last_escape_mono_ms = None;
    }
}

/// Tracks ONLY keys and buttons pressed by the AI agent so interruption/stop
/// performs selective release and never releases physical user keys.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HeldState {
    keys: Vec<String>,
    buttons: Vec<MouseButton>,
}

impl HeldState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_key_down(&mut self, key: &str) {
        let norm = normalize_key_name(key);
        if !self.keys.contains(&norm) {
            self.keys.push(norm);
        }
    }

    pub fn record_key_up(&mut self, key: &str) {
        let norm = normalize_key_name(key);
        self.keys.retain(|k| k != &norm);
    }

    pub fn record_button_down(&mut self, button: MouseButton) {
        if !self.buttons.contains(&button) {
            self.buttons.push(button);
        }
    }

    pub fn record_button_up(&mut self, button: MouseButton) {
        self.buttons.retain(|b| *b != button);
    }

    pub fn has_held_inputs(&self) -> bool {
        !self.keys.is_empty() || !self.buttons.is_empty()
    }

    pub fn held_keys(&self) -> &[String] {
        &self.keys
    }

    pub fn held_buttons(&self) -> &[MouseButton] {
        &self.buttons
    }

    pub fn held_modifiers(&self) -> Vec<String> {
        self.keys
            .iter()
            .filter(|k| is_modifier_key(k))
            .cloned()
            .collect()
    }

    /// Drains all AI-held keys and buttons for selective release.
    pub fn drain(&mut self) -> (Vec<String>, Vec<MouseButton>) {
        (
            std::mem::take(&mut self.keys),
            std::mem::take(&mut self.buttons),
        )
    }
}

/// Summary of a selective release operation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReleaseReport {
    pub released_keys: Vec<String>,
    pub released_buttons: Vec<MouseButton>,
}

/// Recorded physical interruption details.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InterruptEvent {
    pub channel: InterruptChannel,
    pub observed_at_mono_ms: f64,
    pub observed_at_ntp_ms: u64,
    pub kill_switch_triggered: bool,
}

/// NACK wire event paired with client monotonic observation timestamp.
#[derive(Debug, Clone, PartialEq)]
pub struct InputNack {
    pub event: ClientEvent,
    pub observed_at_mono_ms: f64,
}

#[derive(Debug, Clone)]
struct ChannelState {
    quiet_period_ms: f64,
    last_interrupt_mono_ms: Option<f64>,
    last_interrupt_ntp_ms: Option<u64>,
}

impl ChannelState {
    fn new(quiet_period_ms: f64) -> Self {
        Self {
            quiet_period_ms: quiet_period_ms.max(0.0),
            last_interrupt_mono_ms: None,
            last_interrupt_ntp_ms: None,
        }
    }

    fn record(&mut self, mono_ms: f64, ntp_ms: u64) {
        self.last_interrupt_mono_ms = Some(mono_ms);
        self.last_interrupt_ntp_ms = Some(ntp_ms);
    }

    fn is_quiet(&self, now_mono_ms: f64) -> bool {
        match self.last_interrupt_mono_ms {
            None => true,
            Some(last) => (now_mono_ms - last) >= self.quiet_period_ms,
        }
    }
}

#[derive(Debug)]
struct MonitorInner {
    pointer: ChannelState,
    keyboard: ChannelState,
    click: ChannelState,
    double_escape: DoubleEscapeDetector,
    kill_switch_triggered: bool,
    held: HeldState,
    last_any_interrupt_ntp_ms: Option<u64>,
    last_any_interrupt_mono_ms: Option<f64>,
}

/// Thread-safe interruption monitor coordinating per-channel quiet periods,
/// magic-tag isolation, double-Escape kill switch, selective release, stale-context
/// rejection, and `computer.input.nack` generation.
#[derive(Debug)]
pub struct InterruptionMonitor {
    inner: Mutex<MonitorInner>,
}

impl Default for InterruptionMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl InterruptionMonitor {
    pub fn new() -> Self {
        Self::with_quiet_periods(
            DEFAULT_POINTER_QUIET_MS,
            DEFAULT_KEYBOARD_QUIET_MS,
            DEFAULT_CLICK_QUIET_MS,
        )
    }

    pub fn with_quiet_periods(pointer_ms: f64, keyboard_ms: f64, click_ms: f64) -> Self {
        Self {
            inner: Mutex::new(MonitorInner {
                pointer: ChannelState::new(pointer_ms),
                keyboard: ChannelState::new(keyboard_ms),
                click: ChannelState::new(click_ms),
                double_escape: DoubleEscapeDetector::default(),
                kill_switch_triggered: false,
                held: HeldState::new(),
                last_any_interrupt_ntp_ms: None,
                last_any_interrupt_mono_ms: None,
            }),
        }
    }

    /// Magic-tag filter identifying events injected by the agent.
    #[inline]
    pub fn is_agent_event(dw_extra_info: usize) -> bool {
        is_agent_event(dw_extra_info)
    }

    pub fn record_agent_key_down(&self, key: &str) {
        self.inner.lock().held.record_key_down(key);
    }

    pub fn record_agent_key_up(&self, key: &str) {
        self.inner.lock().held.record_key_up(key);
    }

    pub fn record_agent_button_down(&self, button: MouseButton) {
        self.inner.lock().held.record_button_down(button);
    }

    pub fn record_agent_button_up(&self, button: MouseButton) {
        self.inner.lock().held.record_button_up(button);
    }

    pub fn has_held_inputs(&self) -> bool {
        self.inner.lock().held.has_held_inputs()
    }

    pub fn held_modifiers(&self) -> Vec<String> {
        self.inner.lock().held.held_modifiers()
    }

    pub fn has_held_button(&self) -> bool {
        !self.inner.lock().held.held_buttons().is_empty()
    }

    pub fn held_snapshot(&self) -> HeldState {
        self.inner.lock().held.clone()
    }

    /// Records a raw OS event on `channel`, ignoring agent-tagged events.
    pub fn record_physical_event(
        &self,
        channel: InterruptChannel,
        dw_extra_info: usize,
        mono_ms: f64,
        ntp_ms: u64,
    ) -> Option<InterruptEvent> {
        if is_agent_event(dw_extra_info) {
            return None;
        }
        let mut inner = self.inner.lock();
        let state = match channel {
            InterruptChannel::Pointer => &mut inner.pointer,
            InterruptChannel::Keyboard => &mut inner.keyboard,
            InterruptChannel::Click => &mut inner.click,
        };
        state.record(mono_ms, ntp_ms);
        inner.last_any_interrupt_ntp_ms = Some(
            inner
                .last_any_interrupt_ntp_ms
                .map_or(ntp_ms, |prev| prev.max(ntp_ms)),
        );
        inner.last_any_interrupt_mono_ms = Some(
            inner
                .last_any_interrupt_mono_ms
                .map_or(mono_ms, |prev| prev.max(mono_ms)),
        );
        Some(InterruptEvent {
            channel,
            observed_at_mono_ms: mono_ms,
            observed_at_ntp_ms: ntp_ms,
            kill_switch_triggered: inner.kill_switch_triggered,
        })
    }

    /// Records a physical `Escape` key press, firing the emergency kill switch
    /// when two presses arrive within `1000 ms`.
    pub fn record_physical_escape(
        &self,
        dw_extra_info: usize,
        mono_ms: f64,
        ntp_ms: u64,
    ) -> Option<InterruptEvent> {
        if is_agent_event(dw_extra_info) {
            return None;
        }
        let mut inner = self.inner.lock();
        let triggered = inner.double_escape.register_escape_at(mono_ms);
        if triggered {
            inner.kill_switch_triggered = true;
        }
        inner.keyboard.record(mono_ms, ntp_ms);
        inner.last_any_interrupt_ntp_ms = Some(
            inner
                .last_any_interrupt_ntp_ms
                .map_or(ntp_ms, |prev| prev.max(ntp_ms)),
        );
        inner.last_any_interrupt_mono_ms = Some(
            inner
                .last_any_interrupt_mono_ms
                .map_or(mono_ms, |prev| prev.max(mono_ms)),
        );
        Some(InterruptEvent {
            channel: InterruptChannel::Keyboard,
            observed_at_mono_ms: mono_ms,
            observed_at_ntp_ms: ntp_ms,
            kill_switch_triggered: triggered,
        })
    }

    pub fn is_channel_quiet(&self, channel: InterruptChannel, now_mono_ms: f64) -> bool {
        let inner = self.inner.lock();
        match channel {
            InterruptChannel::Pointer => inner.pointer.is_quiet(now_mono_ms),
            InterruptChannel::Keyboard => inner.keyboard.is_quiet(now_mono_ms),
            InterruptChannel::Click => inner.click.is_quiet(now_mono_ms),
        }
    }

    pub fn is_in_quiet_period(&self, now_mono_ms: f64) -> bool {
        let inner = self.inner.lock();
        !inner.pointer.is_quiet(now_mono_ms)
            || !inner.keyboard.is_quiet(now_mono_ms)
            || !inner.click.is_quiet(now_mono_ms)
    }

    pub fn last_interrupt_mono_ms(&self, channel: InterruptChannel) -> Option<f64> {
        let inner = self.inner.lock();
        match channel {
            InterruptChannel::Pointer => inner.pointer.last_interrupt_mono_ms,
            InterruptChannel::Keyboard => inner.keyboard.last_interrupt_mono_ms,
            InterruptChannel::Click => inner.click.last_interrupt_mono_ms,
        }
    }

    pub fn last_interrupt_ntp_ms(&self) -> Option<u64> {
        self.inner.lock().last_any_interrupt_ntp_ms
    }

    pub fn last_any_interrupt_mono_ms(&self) -> Option<f64> {
        self.inner.lock().last_any_interrupt_mono_ms
    }

    pub fn is_kill_switch_triggered(&self) -> bool {
        self.inner.lock().kill_switch_triggered
    }

    pub fn clear_kill_switch(&self) {
        let mut inner = self.inner.lock();
        inner.kill_switch_triggered = false;
        inner.double_escape.reset();
    }

    /// Returns true if a frame captured at `capture_ntp_ms` predates or coincides with
    /// the most recent physical user interruption boundary.
    pub fn is_stale_context(&self, capture_ntp_ms: u64) -> bool {
        self.inner
            .lock()
            .last_any_interrupt_ntp_ms
            .is_some_and(|last| capture_ntp_ms <= last)
    }

    /// Releases ONLY keys and mouse buttons held by the AI agent (LIFO for keys).
    /// Physical user keys are never touched.
    pub fn selective_release(
        &self,
        backend: &dyn InputBackend,
    ) -> Result<ReleaseReport, InputError> {
        let (keys, buttons) = self.inner.lock().held.drain();
        let mut released_buttons = Vec::with_capacity(buttons.len());
        let mut released_keys = Vec::with_capacity(keys.len());
        let mut first_err: Option<InputError> = None;

        for button in buttons.into_iter().rev() {
            match backend.mouse_up(button) {
                Ok(()) => released_buttons.push(button),
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        for key in keys.into_iter().rev() {
            match backend.key_up(&key) {
                Ok(()) => released_keys.push(key),
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(ReleaseReport {
            released_keys,
            released_buttons,
        })
    }

    /// Constructs a `ClientEvent::ComputerInputNack` populated with current `held_modifiers`
    /// and NTP timestamp, paired with the client monotonic timestamp.
    pub fn build_nack(
        &self,
        code: impl Into<String>,
        command_id: Option<String>,
        message: impl Into<String>,
        mono_ms: f64,
        ntp_ms: u64,
    ) -> InputNack {
        let held_modifiers = self.held_modifiers();
        let event = ClientEvent::ComputerInputNack {
            event_id: format!("nack_{}", Uuid::new_v4().simple()),
            observed_at_ntp_ms: ntp_ms,
            code: code.into(),
            command_id,
            message: message.into(),
            held_modifiers,
        };
        InputNack {
            event,
            observed_at_mono_ms: mono_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{InputEventRecord, SimulatedInputBackend};

    #[test]
    fn magic_tag_filters_agent_events() {
        let monitor = InterruptionMonitor::new();
        assert!(is_agent_event(SKYDIVE_INPUT_MAGIC));
        assert!(is_agent_event(SKYDIVE_INPUT_MAGIC as u32 as usize));
        assert!(!is_agent_event(0));
        assert!(monitor
            .record_physical_event(InterruptChannel::Pointer, SKYDIVE_INPUT_MAGIC, 100.0, 1000)
            .is_none());
        assert_eq!(monitor.last_interrupt_ntp_ms(), None);

        let ev = monitor
            .record_physical_event(InterruptChannel::Pointer, 0, 100.0, 1000)
            .unwrap();
        assert_eq!(ev.channel, InterruptChannel::Pointer);
        assert_eq!(monitor.last_interrupt_ntp_ms(), Some(1000));
    }

    #[test]
    fn double_escape_triggers_within_1s_and_ignores_outside() {
        let mut detector = DoubleEscapeDetector::default();
        assert!(!detector.register_escape_at(1000.0));
        // Outside 1000 ms window -> does not trigger, becomes new anchor.
        assert!(!detector.register_escape_at(2001.0));
        // Within 1000 ms window of 2001.0 -> triggers!
        assert!(detector.register_escape_at(3000.0));
        // Consumed, so a 3rd Escape starts fresh.
        assert!(!detector.register_escape_at(3200.0));

        let monitor = InterruptionMonitor::new();
        // Agent-tagged escape never trips kill switch.
        assert!(monitor
            .record_physical_escape(SKYDIVE_INPUT_MAGIC, 10.0, 100)
            .is_none());
        assert!(!monitor.is_kill_switch_triggered());

        let first = monitor.record_physical_escape(0, 100.0, 1000).unwrap();
        assert!(!first.kill_switch_triggered);
        let second = monitor.record_physical_escape(0, 950.0, 1850).unwrap();
        assert!(second.kill_switch_triggered);
        assert!(monitor.is_kill_switch_triggered());
    }

    #[test]
    fn selective_release_only_releases_agent_held_inputs() {
        let backend = SimulatedInputBackend::new();
        let monitor = InterruptionMonitor::new();

        // Simulate a physical user holding "a" on the backend (NOT recorded in monitor).
        backend.key_down("a").unwrap();
        // Now AI holds "ctrl", "shift", and Left button.
        backend.key_down("ctrl").unwrap();
        monitor.record_agent_key_down("ctrl");
        backend.key_down("shift").unwrap();
        monitor.record_agent_key_down("shift");
        backend.mouse_down(MouseButton::Left).unwrap();
        monitor.record_agent_button_down(MouseButton::Left);
        backend.clear_events();

        let report = monitor.selective_release(&backend).unwrap();
        assert_eq!(report.released_buttons, vec![MouseButton::Left]);
        assert_eq!(report.released_keys, vec!["shift", "ctrl"]);
        assert!(!monitor.has_held_inputs());

        // User's physical "a" key was NEVER released!
        assert_eq!(backend.held_keys(), vec!["a"]);
        assert!(backend.held_buttons().is_empty());
        assert_eq!(
            backend.events(),
            vec![
                InputEventRecord::MouseUp {
                    button: MouseButton::Left
                },
                InputEventRecord::KeyUp {
                    key: "shift".into()
                },
                InputEventRecord::KeyUp { key: "ctrl".into() },
            ]
        );
    }

    #[test]
    fn nack_includes_held_modifiers_and_stale_context_rejects_old_frames() {
        let monitor = InterruptionMonitor::with_quiet_periods(300.0, 500.0, 400.0);
        monitor.record_agent_key_down("ctrl");
        monitor.record_agent_key_down("x");
        monitor.record_agent_key_down("shift");
        monitor.record_physical_event(InterruptChannel::Click, 0, 200.0, 5000);

        assert!(!monitor.is_channel_quiet(InterruptChannel::Click, 599.0));
        assert!(monitor.is_channel_quiet(InterruptChannel::Click, 600.0));
        assert!(monitor.is_channel_quiet(InterruptChannel::Pointer, 210.0));

        assert!(monitor.is_stale_context(4999));
        assert!(monitor.is_stale_context(5000));
        assert!(!monitor.is_stale_context(5001));

        let nack = monitor.build_nack(
            "user_interrupted",
            Some("cmd_42".into()),
            "physical click detected",
            250.0,
            5050,
        );
        assert_eq!(nack.observed_at_mono_ms, 250.0);
        match nack.event {
            ClientEvent::ComputerInputNack {
                observed_at_ntp_ms,
                code,
                command_id,
                held_modifiers,
                ..
            } => {
                assert_eq!(observed_at_ntp_ms, 5050);
                assert_eq!(code, "user_interrupted");
                assert_eq!(command_id.as_deref(), Some("cmd_42"));
                assert_eq!(held_modifiers, vec!["ctrl", "shift"]);
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }
}
