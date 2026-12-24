pub mod channel;
pub mod config;
pub mod gateway;
pub mod reservation;
pub mod rtcp;
pub mod signaling;
#[cfg(feature = "webrtc-native")]
pub mod webrtc_peer;

pub use channel::{
    validate_sdp_bundle_order, ChannelStats, EventChannel, LoopbackChannelPair,
    LoopbackClientChannel, LoopbackServerChannel, SdpAnswerBuilder, SdpOfferBuilder,
};
pub use config::{
    build_http_client, detect_proxy_tun_conflict_from_env_and_ifaces,
    detect_windows_proxy_tun_conflict, parse_field_trials, FieldTrials, ProxyConfig,
    ProxyConflictReport, ProxyMode, ScreenshareBweConfig, TransportSettings,
    DEFAULT_CONSENT_FAILURES, DEFAULT_CONSENT_INTERVAL_MS, DEFAULT_DC_ID, DEFAULT_DC_ORDERED,
    DEFAULT_ENDPOINT_URL, DEFAULT_ICE_GATHER_POLL_MS, DEFAULT_RTP_HISTORY_SIZE,
};
pub use gateway::{
    start_local_signaling_server, start_local_signaling_server_with_config, LocalGatewayConfig,
    LocalSignalingServer,
};
pub use reservation::{
    parse_cache_expires_at, ReservationMetrics, ReservationPool, RtcReservation,
    CACHE_EXPIRES_AT_HEADER,
};
pub use rtcp::{NtpClockMapper, RtcpStats, RtpHistoryRing, RtpPacketRecord, SenderReportSample};
pub use signaling::{
    validate_offer_request, SignalingAuth, SignalingClient, SignalingErrorKind,
    PRODUCT_SKU_HEADER, PRODUCT_SKU_VALUE,
};
#[cfg(feature = "webrtc-native")]
pub use webrtc_peer::WebRtcNativePeer;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TransportError {
    #[error("protocol error: {0}")]
    Protocol(#[from] skydive_protocol::ProtocolError),

    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid URL: {0}")]
    InvalidUrl(String),

    #[error("invalid HTTP header: {0}")]
    InvalidHeader(String),

    #[error("invalid WebRTC field trials: {0}")]
    InvalidFieldTrials(String),

    #[error("proxy configuration error: {0}")]
    ProxyConfig(String),

    #[error("payload '{field}' exceeds {limit} bytes (got {actual})")]
    PayloadTooLarge {
        field: &'static str,
        actual: usize,
        limit: usize,
    },

    #[error("invalid SDP: {0}")]
    InvalidSdp(String),

    #[error("event channel is closed")]
    ChannelClosed,

    #[error("signaling rejected (HTTP {status}, {kind:?}, code={code}): {message}")]
    SignalingRejected {
        status: u16,
        kind: SignalingErrorKind,
        code: String,
        message: String,
        param: Option<String>,
    },

    #[error("WebRTC error: {0}")]
    WebRtc(String),
}
