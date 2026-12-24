#[cfg(windows)]
pub mod takeover;
pub mod backend;
pub mod executor;
pub mod focus_router;
pub mod interruption;
pub mod kinematics;

pub use backend::{
    is_extended_vk, is_modifier_key, key_name_to_vk, normalize_key_name, resolve_symbolic_hotkey,
    InputBackend, InputEventRecord, PointerBackendKind, SimulatedInputBackend, Win32InputBackend,
};
pub use executor::{
    compute_effective_sleep_ms, BatchExecutionOutcome, ClickPacingState, DualStreamExecutor,
    ExecutorConfig, LiveTypingState, MonotonicClock, NoopOverlaySink, OverlaySink,
    SystemMonotonicClock, WriteJob, WriteJobKind,
};
pub use focus_router::{
    ComposerBuffer, ComposerKey, FocusMode, FocusRouteOutcome, ReverseVirtualFocusRouter,
    TargetWindow,
};
pub use interruption::{
    is_agent_event, DoubleEscapeDetector, HeldState, InputNack, InterruptChannel, InterruptEvent,
    InterruptionMonitor, ReleaseReport, DEFAULT_CLICK_QUIET_MS, DEFAULT_DOUBLE_ESCAPE_WINDOW_MS,
    DEFAULT_KEYBOARD_QUIET_MS, DEFAULT_POINTER_QUIET_MS,
};
pub use kinematics::{AccelerationCurve, CursorKinematics, DragPlan, MotionStep};

use thiserror::Error;

/// Errors returned by input backends, interruption release, and the dual-stream executor.
#[derive(Debug, Error)]
pub enum InputError {
    #[error("unknown key: {0}")]
    UnknownKey(String),
    #[error("unknown hotkey: {0}")]
    UnknownHotkey(String),
    #[error("input backend error: {0}")]
    BackendError(String),
    #[error("out-of-order batch_seq: received {received}, last {last}")]
    OutOfOrderBatch { received: u64, last: u64 },
    #[error("async write queue is full")]
    WriteQueueFull,
    #[error("async write queue is closed")]
    WriteQueueClosed,
    #[error("overlay error: {0}")]
    OverlayError(String),
    #[error("input interrupted: {0}")]
    Interrupted(String),
}

pub fn crate_name() -> &'static str {
    "skydive-input"
}
