pub mod commands;
pub mod coords;
pub mod dsl;
pub mod error;
pub mod events;
pub mod session;

pub use commands::*;
pub use coords::*;
pub use dsl::*;
pub use error::*;
pub use events::*;
pub use session::*;

/// Wire protocol version identifier sent in User-Agent header.
pub const PROTOCOL_VERSION: &str = "SkydiveEvents/1";
pub const CLIENT_USER_AGENT: &str = "Skydive/1.0 (Windows) SkydiveEvents/1";
pub const DEFAULT_CLIENT_VERSION: &str = "26.1215.4371.0";

/// Payload & size limits matching observed Skydive wire constraints.
pub const MAX_DATA_CHANNEL_EVENT_BYTES: usize = 65_536;
pub const MAX_USER_INPUT_BYTES: usize = 8_192;
pub const MAX_SPOKEN_SUMMARY_BYTES: usize = 512;
pub const MAX_CONTEXT_BYTES: usize = 32_768;
pub const MAX_STATE_SNAPSHOT_BYTES: usize = 7 * 1024 * 1024;
pub const MAX_BOOTSTRAP_SESSION_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_OFFER_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_ATTACHMENT_BLOB_BYTES: usize = 8 * 1024 * 1024;

/// 32x32 vision patch grid geometry constraints.
pub const PATCH_SIZE_PX: u32 = 32;
pub const MIN_FRAME_DIM_PX: u32 = 64;
pub const MAX_PATCHES_PER_AXIS: u32 = 255;
pub const MAX_FRAME_DIM_PX: u32 = MAX_PATCHES_PER_AXIS * PATCH_SIZE_PX; // 8160
pub const CRUISING_PATCH_BUDGET: u32 = 768;
pub const INSPECT_PATCH_BUDGET: u32 = 2_048;
pub const HARD_MAX_PATCH_BUDGET: u32 = 4_096;

/// Persistent context & streaming defaults.
pub const DEFAULT_CONTEXT_TOKENS: usize = 524_288;
pub const DEFAULT_FPS_CAP: u32 = 30;
pub const DEFAULT_CAPTURE_FPS: f64 = 60.0;
pub const DEFAULT_THUMBNAIL_STRIP_PX: f64 = 112.0;
pub const MAX_CANVAS_WINDOWS: usize = 32;
pub const RECENT_FRAME_HISTORY_LEN: usize = 1_024;

/// Audio defaults (48 kHz stereo PCM, 10 ms IOBuffer, 30 s backlog watchdog).
pub const AUDIO_SAMPLE_RATE_HZ: u32 = 48_000;
pub const AUDIO_CHANNELS: u16 = 2;
pub const AUDIO_BUFFER_MS: u32 = 10;
pub const AUDIO_MAX_SINGLE_BUFFER_FRAMES: usize = 9_600;
pub const AUDIO_BACKLOG_ALARM_SECS: u64 = 30;

/// Kinematics, typing, ink, and safety defaults.
pub const CURSOR_DELIBERATE_PTS_PER_SEC: f64 = 2_600.0;
pub const CURSOR_BALANCED_PTS_PER_SEC: f64 = 5_200.0;
pub const CURSOR_LOG_REF_DISTANCE_PTS: f64 = 600.0;
pub const TEXT_EVENT_INTERVAL_US: u64 = 250; // 0.25 ms
pub const RASTER_SPEED_MULTIPLIER: f64 = 4.0;
pub const GUARDIAN_DENY_THRESHOLD: f64 = 0.2308;

/// Magic tag written to dwExtraInfo (Win32) / eventSourceUserData (macOS) to distinguish AI events from human input.
pub const SKYDIVE_INPUT_MAGIC: usize = 0x534B_5944_4956_4531; // "SKYDIVE1"

/// Official Skydive WebRTC field trials string.
pub const SKYDIVE_WEBRTC_FIELD_TRIALS: &str = "WebRTC-ForceDtls13/Enabled/WebRTC-Sctp-Snap/Enabled/WebRTC-IceHandshakeDtls/Enabled/WebRTC-ProbingScreenshareBwe/2.0,2875,80,40,-60,3/WebRTC-Pacer-PadInSilence/Enabled/WebRTC-Bwe-ProbingBehavior/min_packet_size:0/";
pub const INITIAL_BWE_BPS: u64 = 2_000_000;
pub const WIREGUARD_SAFE_RTP_PAYLOAD_MAX: usize = 1_050;
