pub mod color;
pub mod ink;
pub mod raster;
pub mod scene;
pub mod win32_window;

pub use color::{Rgba, PALETTE_NAMES};
pub use ink::{
    plan_playback_segments, tool_spec, total_playback_duration_ms, InkAction, InkBlendMode,
    InkClipboard, InkEngine, SelectionBox, TimedStrokeSegment, ToolSpec, ALL_INK_GESTURES,
    ALL_INK_TOOLS,
};
pub use raster::{CursorState, RgbaCanvas};
pub use scene::{CanvasInfo, ConfirmPill, CursorVisual, OverlayScene, DEFAULT_CANVAS_ID};
pub use skydive_protocol::{MAX_CANVAS_WINDOWS, RASTER_SPEED_MULTIPLIER};
pub use win32_window::{
    Win32OverlayWindow, DISPLAY_AFFINITY_EXCLUDE_FROM_CAPTURE, OVERLAY_EX_STYLE_BITS,
};

/// Errors produced by overlay parsing, scene management, ink operations, or Win32 presentation.
#[derive(Debug, thiserror::Error)]
pub enum OverlayError {
    #[error("invalid color specification: {0}")]
    InvalidColor(String),
    #[error("canvas window limit reached (max {max})")]
    CanvasLimitReached { max: usize },
    #[error("canvas not found: {0}")]
    CanvasNotFound(String),
    #[error("invalid canvas action: {0}")]
    InvalidCanvasAction(String),
    #[error("invalid overlay command: {0}")]
    InvalidCommand(String),
    #[error("invalid overlay dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },
    #[error("headless environment does not support overlay window: {0}")]
    HeadlessUnsupported(String),
    #[error("failed to create Win32 overlay window: {0}")]
    WindowCreationFailed(String),
    #[error("failed to set window display affinity: {0}")]
    DisplayAffinityFailed(String),
    #[error("failed to present RGBA overlay frame: {0}")]
    PresentFailed(String),
}

pub fn crate_name() -> &'static str {
    "skydive-overlay"
}
