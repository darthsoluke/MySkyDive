use crate::config::{DEFAULT_DC_ID, DEFAULT_DC_ORDERED};
use crate::TransportError;
use async_trait::async_trait;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use skydive_protocol::{
    decode_client_event, decode_server_event, encode_event, now_ntp_ms, ClientEvent,
    ProtocolError, ServerEvent, MAX_DATA_CHANNEL_EVENT_BYTES,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex as AsyncMutex};

/// Runtime statistics for a Skydive pre-negotiated SCTP event channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelStats {
    pub dcid: u16,
    pub ordered: bool,
    pub sent_messages: u64,
    pub sent_bytes: u64,
    pub received_messages: u64,
    pub received_bytes: u64,
    pub rejected_oversized: u64,
    pub channel_open_at_ms: Option<u64>,
    pub session_created_at_ms: Option<u64>,
    pub channel_open_to_session_created_ms: Option<u64>,
}

impl ChannelStats {
    pub fn new(dcid: u16, ordered: bool) -> Self {
        Self {
            dcid,
            ordered,
            sent_messages: 0,
            sent_bytes: 0,
            received_messages: 0,
            received_bytes: 0,
            rejected_oversized: 0,
            channel_open_at_ms: Some(now_ntp_ms()),
            session_created_at_ms: None,
            channel_open_to_session_created_ms: None,
        }
    }
}

/// Abstract bidirectional transport for `SkydiveEvents/1` over pre-negotiated `dcid=0`.
#[async_trait]
pub trait EventChannel: Send + Sync {
    async fn send_client_event(&self, event: &ClientEvent) -> Result<(), TransportError>;
    async fn recv_server_event(&self) -> Result<Option<ServerEvent>, TransportError>;
    async fn close(&self) -> Result<(), TransportError>;
    fn is_open(&self) -> bool;
    fn stats(&self) -> ChannelStats;
}

/// Bounded in-memory loopback pair implementing Skydive's `dcid=0`, ordered, 64 KiB DataChannel.
pub struct LoopbackChannelPair {
    pub client: LoopbackClientChannel,
    pub server: LoopbackServerChannel,
}

impl LoopbackChannelPair {
    pub fn new(capacity: usize) -> Self {
        Self::new_with_config(capacity, DEFAULT_DC_ID, DEFAULT_DC_ORDERED)
    }

    pub fn new_with_config(capacity: usize, dcid: u16, ordered: bool) -> Self {
        let cap = capacity.max(1);
        let (c2s_tx, c2s_rx) = mpsc::channel::<String>(cap);
        let (s2c_tx, s2c_rx) = mpsc::channel::<String>(cap);
        let open = Arc::new(AtomicBool::new(true));

        let client = LoopbackClientChannel {
            tx: c2s_tx,
            rx: AsyncMutex::new(s2c_rx),
            open: Arc::clone(&open),
            stats: Mutex::new(ChannelStats::new(dcid, ordered)),
        };
        let server = LoopbackServerChannel {
            tx: s2c_tx,
            rx: AsyncMutex::new(c2s_rx),
            open,
            stats: Mutex::new(ChannelStats::new(dcid, ordered)),
        };
        Self { client, server }
    }

    pub fn split(self) -> (LoopbackClientChannel, LoopbackServerChannel) {
        (self.client, self.server)
    }
}

pub struct LoopbackClientChannel {
    tx: mpsc::Sender<String>,
    rx: AsyncMutex<mpsc::Receiver<String>>,
    open: Arc<AtomicBool>,
    stats: Mutex<ChannelStats>,
}

impl LoopbackClientChannel {
    /// Sends a raw JSON string, enforcing `MAX_DATA_CHANNEL_EVENT_BYTES` (65,536B).
    pub async fn send_raw(&self, raw: String) -> Result<(), TransportError> {
        if !self.open.load(Ordering::Acquire) {
            return Err(TransportError::ChannelClosed);
        }
        if raw.len() > MAX_DATA_CHANNEL_EVENT_BYTES {
            self.stats.lock().rejected_oversized += 1;
            return Err(TransportError::Protocol(ProtocolError::EventTooLarge {
                actual: raw.len(),
                limit: MAX_DATA_CHANNEL_EVENT_BYTES,
            }));
        }
        let len = raw.len() as u64;
        self.tx
            .send(raw)
            .await
            .map_err(|_| TransportError::ChannelClosed)?;
        let mut stats = self.stats.lock();
        stats.sent_messages += 1;
        stats.sent_bytes += len;
        Ok(())
    }
}

#[async_trait]
impl EventChannel for LoopbackClientChannel {
    async fn send_client_event(&self, event: &ClientEvent) -> Result<(), TransportError> {
        if !self.open.load(Ordering::Acquire) {
            return Err(TransportError::ChannelClosed);
        }
        let encoded = match encode_event(event) {
            Ok(encoded) => encoded,
            Err(err @ ProtocolError::EventTooLarge { .. }) => {
                self.stats.lock().rejected_oversized += 1;
                return Err(TransportError::Protocol(err));
            }
            Err(err) => return Err(TransportError::Protocol(err)),
        };
        let len = encoded.len() as u64;
        self.tx
            .send(encoded)
            .await
            .map_err(|_| TransportError::ChannelClosed)?;
        let mut stats = self.stats.lock();
        stats.sent_messages += 1;
        stats.sent_bytes += len;
        Ok(())
    }

    async fn recv_server_event(&self) -> Result<Option<ServerEvent>, TransportError> {
        let maybe_raw = {
            let mut rx = self.rx.lock().await;
            rx.recv().await
        };
        let Some(raw) = maybe_raw else {
            self.open.store(false, Ordering::Release);
            return Ok(None);
        };
        let event = match decode_server_event(&raw) {
            Ok(ev) => ev,
            Err(err @ ProtocolError::EventTooLarge { .. }) => {
                self.stats.lock().rejected_oversized += 1;
                return Err(TransportError::Protocol(err));
            }
            Err(err) => return Err(TransportError::Protocol(err)),
        };

        let mut stats = self.stats.lock();
        stats.received_messages += 1;
        stats.received_bytes += raw.len() as u64;
        if matches!(event, ServerEvent::SessionCreated { .. })
            && stats.session_created_at_ms.is_none()
        {
            let created_ms = now_ntp_ms();
            stats.session_created_at_ms = Some(created_ms);
            if let Some(open_ms) = stats.channel_open_at_ms {
                stats.channel_open_to_session_created_ms =
                    Some(created_ms.saturating_sub(open_ms));
            }
        }
        Ok(Some(event))
    }

    async fn close(&self) -> Result<(), TransportError> {
        self.open.store(false, Ordering::Release);
        Ok(())
    }

    fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    fn stats(&self) -> ChannelStats {
        self.stats.lock().clone()
    }
}

pub struct LoopbackServerChannel {
    tx: mpsc::Sender<String>,
    rx: AsyncMutex<mpsc::Receiver<String>>,
    open: Arc<AtomicBool>,
    stats: Mutex<ChannelStats>,
}

impl LoopbackServerChannel {
    pub async fn send_server_event(&self, event: &ServerEvent) -> Result<(), TransportError> {
        if !self.open.load(Ordering::Acquire) {
            return Err(TransportError::ChannelClosed);
        }
        let encoded = match encode_event(event) {
            Ok(encoded) => encoded,
            Err(err @ ProtocolError::EventTooLarge { .. }) => {
                self.stats.lock().rejected_oversized += 1;
                return Err(TransportError::Protocol(err));
            }
            Err(err) => return Err(TransportError::Protocol(err)),
        };
        self.send_raw(encoded).await
    }

    pub async fn send_raw(&self, raw: String) -> Result<(), TransportError> {
        if !self.open.load(Ordering::Acquire) {
            return Err(TransportError::ChannelClosed);
        }
        if raw.len() > MAX_DATA_CHANNEL_EVENT_BYTES {
            self.stats.lock().rejected_oversized += 1;
            return Err(TransportError::Protocol(ProtocolError::EventTooLarge {
                actual: raw.len(),
                limit: MAX_DATA_CHANNEL_EVENT_BYTES,
            }));
        }
        let len = raw.len() as u64;
        self.tx
            .send(raw)
            .await
            .map_err(|_| TransportError::ChannelClosed)?;
        let mut stats = self.stats.lock();
        stats.sent_messages += 1;
        stats.sent_bytes += len;
        Ok(())
    }

    pub async fn recv_client_event(&self) -> Result<Option<ClientEvent>, TransportError> {
        let maybe_raw = {
            let mut rx = self.rx.lock().await;
            rx.recv().await
        };
        let Some(raw) = maybe_raw else {
            self.open.store(false, Ordering::Release);
            return Ok(None);
        };
        let event = decode_client_event(&raw)?;
        let mut stats = self.stats.lock();
        stats.received_messages += 1;
        stats.received_bytes += raw.len() as u64;
        Ok(Some(event))
    }

    pub async fn close(&self) {
        self.open.store(false, Ordering::Release);
    }

    pub fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    pub fn stats(&self) -> ChannelStats {
        self.stats.lock().clone()
    }
}

/// Builds a Skydive SDP Offer with exact `BUNDLE 0 1 2` section ordering:
/// 0: `m=audio opus/48000/2`, 1: `m=video H264/90000 42e01f`,
/// 2: `m=application UDP/DTLS/SCTP sctp-port:5000`.
#[derive(Debug, Clone)]
pub struct SdpOfferBuilder {
    session_id: u64,
    ip: String,
    ice_ufrag: String,
    ice_pwd: String,
    fingerprint: String,
    setup: String,
    sctp_port: u16,
    candidates: Vec<String>,
}

impl Default for SdpOfferBuilder {
    fn default() -> Self {
        Self {
            session_id: 1_700_000_000_001,
            ip: "127.0.0.1".to_string(),
            ice_ufrag: "skydiveoffer".to_string(),
            ice_pwd: "skydiveofferpassword123456".to_string(),
            fingerprint:
                "00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF"
                    .to_string(),
            setup: "actpass".to_string(),
            sctp_port: 5_000,
            candidates: Vec::new(),
        }
    }
}

impl SdpOfferBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ip(mut self, ip: impl Into<String>) -> Self {
        self.ip = ip.into();
        self
    }

    pub fn ice_credentials(mut self, ufrag: impl Into<String>, pwd: impl Into<String>) -> Self {
        self.ice_ufrag = ufrag.into();
        self.ice_pwd = pwd.into();
        self
    }

    pub fn fingerprint(mut self, sha256: impl Into<String>) -> Self {
        self.fingerprint = sha256.into();
        self
    }

    pub fn setup(mut self, setup: impl Into<String>) -> Self {
        self.setup = setup.into();
        self
    }

    pub fn candidate(mut self, candidate: impl Into<String>) -> Self {
        self.candidates.push(candidate.into());
        self
    }

    pub fn build(&self) -> String {
        render_bundle_sdp(
            self.session_id,
            &self.ip,
            &self.ice_ufrag,
            &self.ice_pwd,
            &self.fingerprint,
            false,
            &self.setup,
            self.sctp_port,
            &self.candidates,
        )
    }
}

/// Builds a Skydive SDP Answer with `a=ice-lite`, `a=setup:active`, and exact `BUNDLE 0 1 2` order.
#[derive(Debug, Clone)]
pub struct SdpAnswerBuilder {
    session_id: u64,
    ip: String,
    port: u16,
    ice_ufrag: String,
    ice_pwd: String,
    fingerprint: String,
    setup: String,
    ice_lite: bool,
    sctp_port: u16,
    candidates: Vec<String>,
}

impl Default for SdpAnswerBuilder {
    fn default() -> Self {
        Self {
            session_id: 1_700_000_000_002,
            ip: "127.0.0.1".to_string(),
            port: 34_780,
            ice_ufrag: "skydiveansw".to_string(),
            ice_pwd: "skydiveanswerpassword12345".to_string(),
            fingerprint:
                "AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99"
                    .to_string(),
            setup: "active".to_string(),
            ice_lite: true,
            sctp_port: 5_000,
            candidates: Vec::new(),
        }
    }
}

impl SdpAnswerBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn ip(mut self, ip: impl Into<String>) -> Self {
        self.ip = ip.into();
        self
    }

    pub fn port(mut self, port: u16) -> Self {
        self.port = port;
        self
    }

    pub fn ice_credentials(mut self, ufrag: impl Into<String>, pwd: impl Into<String>) -> Self {
        self.ice_ufrag = ufrag.into();
        self.ice_pwd = pwd.into();
        self
    }

    pub fn fingerprint(mut self, sha256: impl Into<String>) -> Self {
        self.fingerprint = sha256.into();
        self
    }

    pub fn candidate(mut self, candidate: impl Into<String>) -> Self {
        self.candidates.push(candidate.into());
        self
    }

    pub fn build(&self) -> String {
        let mut candidates = self.candidates.clone();
        if candidates.is_empty() {
            candidates.push(format!(
                "a=candidate:1 1 udp 2130706431 {} {} typ host",
                self.ip, self.port
            ));
        }
        render_bundle_sdp(
            self.session_id,
            &self.ip,
            &self.ice_ufrag,
            &self.ice_pwd,
            &self.fingerprint,
            self.ice_lite,
            &self.setup,
            self.sctp_port,
            &candidates,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn render_bundle_sdp(
    session_id: u64,
    ip: &str,
    ice_ufrag: &str,
    ice_pwd: &str,
    fingerprint: &str,
    ice_lite: bool,
    setup: &str,
    sctp_port: u16,
    candidates: &[String],
) -> String {
    let mut lines = vec![
        "v=0".to_string(),
        format!("o=- {session_id} 2 IN IP4 {ip}"),
        "s=-".to_string(),
        "t=0 0".to_string(),
        "a=group:BUNDLE 0 1 2".to_string(),
        "a=msid-semantic: WMS *".to_string(),
    ];
    if ice_lite {
        lines.push("a=ice-lite".to_string());
    }

    // mid:0 audio (opus/48000/2)
    lines.extend([
        "m=audio 9 UDP/TLS/RTP/SAVPF 111".to_string(),
        format!("c=IN IP4 {ip}"),
        "a=rtcp:9 IN IP4 0.0.0.0".to_string(),
        format!("a=ice-ufrag:{ice_ufrag}"),
        format!("a=ice-pwd:{ice_pwd}"),
        format!("a=fingerprint:sha-256 {fingerprint}"),
        format!("a=setup:{setup}"),
        "a=mid:0".to_string(),
        "a=sendrecv".to_string(),
        "a=rtcp-mux".to_string(),
        "a=rtpmap:111 opus/48000/2".to_string(),
        "a=fmtp:111 minptime=10;useinbandfec=1".to_string(),
    ]);
    for c in candidates {
        lines.push(c.clone());
    }

    // mid:1 video (H264/90000 42e01f)
    lines.extend([
        "m=video 9 UDP/TLS/RTP/SAVPF 96".to_string(),
        format!("c=IN IP4 {ip}"),
        "a=rtcp:9 IN IP4 0.0.0.0".to_string(),
        format!("a=ice-ufrag:{ice_ufrag}"),
        format!("a=ice-pwd:{ice_pwd}"),
        format!("a=fingerprint:sha-256 {fingerprint}"),
        format!("a=setup:{setup}"),
        "a=mid:1".to_string(),
        "a=sendonly".to_string(),
        "a=rtcp-mux".to_string(),
        "a=rtpmap:96 H264/90000".to_string(),
        "a=fmtp:96 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f"
            .to_string(),
        "a=rtcp-fb:96 nack".to_string(),
        "a=rtcp-fb:96 nack pli".to_string(),
    ]);

    // mid:2 application (UDP/DTLS/SCTP sctp-port:5000)
    lines.extend([
        "m=application 9 UDP/DTLS/SCTP webrtc-datachannel".to_string(),
        format!("c=IN IP4 {ip}"),
        format!("a=ice-ufrag:{ice_ufrag}"),
        format!("a=ice-pwd:{ice_pwd}"),
        format!("a=fingerprint:sha-256 {fingerprint}"),
        format!("a=setup:{setup}"),
        "a=mid:2".to_string(),
        format!("a=sctp-port:{sctp_port}"),
        format!("a=max-message-size:{MAX_DATA_CHANNEL_EVENT_BYTES}"),
    ]);

    let mut sdp = lines.join("\r\n");
    sdp.push_str("\r\n");
    sdp
}

/// Validates that an SDP conforms to Skydive's `BUNDLE 0 1 2` media ordering.
pub fn validate_sdp_bundle_order(sdp: &str) -> Result<(), TransportError> {
    if !sdp.contains("a=group:BUNDLE 0 1 2") {
        return Err(TransportError::InvalidSdp(
            "missing 'a=group:BUNDLE 0 1 2'".into(),
        ));
    }

    let audio_pos = sdp
        .find("m=audio ")
        .ok_or_else(|| TransportError::InvalidSdp("missing m=audio section".into()))?;
    let video_pos = sdp
        .find("m=video ")
        .ok_or_else(|| TransportError::InvalidSdp("missing m=video section".into()))?;
    let app_pos = sdp
        .find("m=application ")
        .ok_or_else(|| TransportError::InvalidSdp("missing m=application section".into()))?;

    if !(audio_pos < video_pos && video_pos < app_pos) {
        return Err(TransportError::InvalidSdp(
            "media sections must appear in order: m=audio, m=video, m=application".into(),
        ));
    }
    if !sdp.contains("opus/48000/2") {
        return Err(TransportError::InvalidSdp(
            "missing opus/48000/2 audio codec".into(),
        ));
    }
    if !sdp.contains("H264/90000") || !sdp.contains("profile-level-id=42e01f") {
        return Err(TransportError::InvalidSdp(
            "missing H264/90000 profile-level-id=42e01f video codec".into(),
        ));
    }
    if !sdp.contains("UDP/DTLS/SCTP") || !sdp.contains("a=sctp-port:5000") {
        return Err(TransportError::InvalidSdp(
            "missing UDP/DTLS/SCTP with a=sctp-port:5000".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use skydive_protocol::{InputSource, SessionConfig};

    #[tokio::test]
    async fn loopback_channel_preserves_order_and_tracks_startup_timing() {
        let pair = LoopbackChannelPair::new(8);
        let (client, server) = pair.split();

        server
            .send_server_event(&ServerEvent::SessionCreated {
                event_id: "ev_s1".into(),
                session: SessionConfig::default(),
            })
            .await
            .unwrap();

        let received = client.recv_server_event().await.unwrap().unwrap();
        assert!(matches!(received, ServerEvent::SessionCreated { .. }));
        let stats = client.stats();
        assert_eq!(stats.dcid, 0);
        assert!(stats.ordered);
        assert!(stats.channel_open_to_session_created_ms.is_some());

        client
            .send_client_event(&ClientEvent::InputTextAppend {
                event_id: "ev_c1".into(),
                text: "hello".into(),
                source: InputSource::Typed,
                submission_id: None,
            })
            .await
            .unwrap();
        client
            .send_client_event(&ClientEvent::AudioClear {})
            .await
            .unwrap();

        assert!(matches!(
            server.recv_client_event().await.unwrap().unwrap(),
            ClientEvent::InputTextAppend { .. }
        ));
        assert!(matches!(
            server.recv_client_event().await.unwrap().unwrap(),
            ClientEvent::AudioClear {}
        ));
    }

    #[tokio::test]
    async fn loopback_channel_enforces_65kb_event_limit() {
        let pair = LoopbackChannelPair::new(4);
        let (client, server) = pair.split();

        let oversized = ClientEvent::InputTextAppend {
            event_id: "ev_big".into(),
            text: "x".repeat(MAX_DATA_CHANNEL_EVENT_BYTES + 1),
            source: InputSource::Typed,
            submission_id: None,
        };
        let err = client.send_client_event(&oversized).await.unwrap_err();
        assert!(matches!(
            err,
            TransportError::Protocol(ProtocolError::EventTooLarge { .. })
        ));
        assert_eq!(client.stats().rejected_oversized, 1);

        // Also enforce on raw send.
        let raw_big = "y".repeat(MAX_DATA_CHANNEL_EVENT_BYTES + 1);
        let err = server.send_raw(raw_big).await.unwrap_err();
        assert!(matches!(
            err,
            TransportError::Protocol(ProtocolError::EventTooLarge { .. })
        ));
        assert_eq!(server.stats().rejected_oversized, 1);
    }

    #[test]
    fn sdp_offer_and_answer_match_bundle_0_1_2_spec() {
        let offer = SdpOfferBuilder::new().build();
        validate_sdp_bundle_order(&offer).unwrap();
        assert!(!offer.contains("a=ice-lite"));
        assert!(offer.contains("a=setup:actpass"));

        let answer = SdpAnswerBuilder::new().ip("127.0.0.1").port(40000).build();
        validate_sdp_bundle_order(&answer).unwrap();
        assert!(answer.contains("a=ice-lite"));
        assert!(answer.contains("a=setup:active"));
        assert!(answer.contains("a=candidate:1 1 udp 2130706431 127.0.0.1 40000 typ host"));
    }
}
