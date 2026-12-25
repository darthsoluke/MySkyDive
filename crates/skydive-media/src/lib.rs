pub mod audio;
pub mod capture;
pub mod compositor;
pub mod keyword_stop;
pub mod live_audio;
pub mod sei;
pub mod tile_scaler;

pub use audio::{
    resample_to_48k_stereo, AudioChunk, AudioEnvelope, AudioUplinkPipeline, CpalMicCapture,
    MicEvent, MicFsm, MicState, MicTransition, WatchdogStatus, AUDIO_CHUNK_FRAMES,
    AUDIO_CHUNK_SAMPLES, ENVELOPE_BANDS,
};
pub use capture::{
    encode_bgra_to_jpeg, monotonic_us, DxgiCapturer, FrameBuffer, FrameRingBuffer,
    FrameTimestampEntry, GdiCapturer, ScreenCapturer, SyntheticCapturer,
};
pub use compositor::{
    CapturedDisplayFrame, CompositedFrame, DisplayFrameFence, FenceDecision,
    MultiDisplayCompositor, DEFAULT_DISPLAY_FENCE_GRACE,
};
pub use sei::{
    encode_user_data_sei_nalu, escape_rbsp_to_ebsp, extract_all_seis, find_start_code,
    inject_dual_sei, iter_annex_b_nalus, strip_sei_nalus, unescape_ebsp_to_rbsp, AnnexBNalu,
    AnnexBNaluIter, ParsedSeis, TimingSei, UserDataUnregisteredSei, ViewSei,
    DISPLAY_TIME_MISSING_SENTINEL, NAL_TYPE_AUD, NAL_TYPE_PPS, NAL_TYPE_SEI, NAL_TYPE_SPS,
    SEI_PAYLOAD_TYPE_USER_DATA_UNREGISTERED, TIMING_SEI_BODY_LEN, TIMING_SEI_UUID,
    VIEW_SEI_BODY_LEN, VIEW_SEI_UUID,
};
pub use tile_scaler::{
    scale_bgra_frame, scale_bgra_to_dims, scale_bgra_with_stride, ScalingPlan, TileBudgetScaler,
    INSPECT_PLAN_SCALE, MIN_REFERENCE_SCALE,
};

use serde::{Deserialize, Serialize};
use skydive_protocol::{
    compute_target_bitrate_bps, validate_frame_size, ProtocolError, WIREGUARD_SAFE_RTP_PAYLOAD_MAX,
};
use thiserror::Error;

pub fn crate_name() -> &'static str {
    "skydive-media"
}

/// Errors produced across the Skydive media capture, scaling, SEI, compositor, and audio pipeline.
#[derive(Debug, Error)]
pub enum MediaError {
    #[error("invalid dimensions {width}x{height}: {reason}")]
    InvalidDimensions {
        width: u32,
        height: u32,
        reason: String,
    },

    #[error("invalid buffer size: expected {expected} bytes, got {actual}")]
    InvalidBufferSize { expected: usize, actual: usize },

    #[error("protocol validation error: {0}")]
    Protocol(#[from] ProtocolError),

    #[error("SEI error: {0}")]
    Sei(String),

    #[error("screen capture unavailable: {0}")]
    CaptureUnavailable(String),

    #[error("screen capture failed: {0}")]
    CaptureFailed(String),

    #[error("audio device unavailable: {0}")]
    AudioUnavailable(String),

    #[error("audio buffer exceeds max single buffer limit ({frames} > {max_frames} frames)")]
    AudioBufferTooLarge { frames: usize, max_frames: usize },

    #[error("invalid microphone transition from {from:?} on event {event:?}")]
    InvalidMicTransition { from: MicState, event: MicEvent },

    #[error("display index {0} not found")]
    DisplayNotFound(u8),

    #[error("display list is empty")]
    EmptyDisplayList,
}

/// Default keyframe interval in seconds for Skydive H.264 streams.
pub const DEFAULT_KEYINT_SECS: f64 = 2.0;

/// H.264 encoder configuration profile matching Skydive wire constraints:
/// `bframes = 0`, `slices = 1`, `keyint = 2s`, WireGuard-safe RTP payload cap,
/// and exact target bitrate formula from `skydive-protocol`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncoderProfile {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub quality: f64,
    pub target_bitrate_bps: u64,
    pub bframes: u32,
    pub slices: u32,
    pub keyint_secs: f64,
    pub keyint_frames: u32,
    pub max_rtp_payload_bytes: usize,
}

impl EncoderProfile {
    pub fn new(width: u32, height: u32, fps: f64, quality: f64) -> Result<Self, MediaError> {
        validate_frame_size(width, height)?;
        let safe_fps = fps.max(1.0);
        let keyint_secs = DEFAULT_KEYINT_SECS;
        let keyint_frames = (safe_fps * keyint_secs).round().max(1.0) as u32;
        let target_bitrate_bps = compute_target_bitrate_bps(width, height, safe_fps, quality);
        Ok(Self {
            width,
            height,
            fps: safe_fps,
            quality: quality.clamp(0.1, 4.0),
            target_bitrate_bps,
            bframes: 0,
            slices: 1,
            keyint_secs,
            keyint_frames,
            max_rtp_payload_bytes: WIREGUARD_SAFE_RTP_PAYLOAD_MAX,
        })
    }

    pub fn for_cruising(src_w: u32, src_h: u32, fps: f64, quality: f64) -> Result<Self, MediaError> {
        let dims = TileBudgetScaler::default().plan_cruising(src_w, src_h);
        Self::new(dims.width, dims.height, fps, quality)
    }

    pub fn for_inspect(
        src_w: u32,
        src_h: u32,
        fps: f64,
        quality: f64,
    ) -> Result<Option<Self>, MediaError> {
        let scaler = TileBudgetScaler::default();
        let plan = scaler.plan(src_w, src_h);
        match plan.inspect {
            Some(dims) => Ok(Some(Self::new(dims.width, dims.height, fps, quality)?)),
            None => Ok(None),
        }
    }

    pub fn recompute_bitrate(&mut self) {
        self.target_bitrate_bps =
            compute_target_bitrate_bps(self.width, self.height, self.fps, self.quality);
        self.keyint_frames = (self.fps.max(1.0) * self.keyint_secs).round().max(1.0) as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_profile_enforces_skydive_constraints() {
        let p = EncoderProfile::new(1920, 1080, 60.0, 1.0).unwrap();
        assert_eq!(p.target_bitrate_bps, 8_294_400);
        assert_eq!(p.bframes, 0);
        assert_eq!(p.slices, 1);
        assert_eq!(p.keyint_secs, 2.0);
        assert_eq!(p.keyint_frames, 120);
        assert_eq!(p.max_rtp_payload_bytes, WIREGUARD_SAFE_RTP_PAYLOAD_MAX);

        // Odd frame dimensions are rejected.
        assert!(EncoderProfile::new(1921, 1080, 30.0, 1.0).is_err());
    }
}
