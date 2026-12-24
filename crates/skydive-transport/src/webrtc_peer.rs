//! Native `webrtc-rs` v0.12 peer implementation (enabled with `--features webrtc-native`).

use crate::channel::{ChannelStats, EventChannel};
use crate::config::TransportSettings;
use crate::TransportError;
use async_trait::async_trait;
use parking_lot::Mutex;
use skydive_protocol::{
    decode_server_event, encode_event, now_ntp_ms, ClientEvent, ServerEvent,
    MAX_DATA_CHANNEL_EVENT_BYTES,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use webrtc::api::interceptor_registry::register_default_interceptors;
use webrtc::api::media_engine::{MediaEngine, MIME_TYPE_H264, MIME_TYPE_OPUS};
use webrtc::api::APIBuilder;
use webrtc::data_channel::data_channel_init::RTCDataChannelInit;
use webrtc::data_channel::data_channel_message::DataChannelMessage;
use webrtc::data_channel::RTCDataChannel;
use webrtc::ice_transport::ice_gathering_state::RTCIceGatheringState;
use webrtc::interceptor::registry::Registry;
use webrtc::peer_connection::configuration::RTCConfiguration;
use webrtc::peer_connection::sdp::session_description::RTCSessionDescription;
use webrtc::peer_connection::RTCPeerConnection;
use webrtc::rtp_transceiver::rtp_codec::RTCRtpCodecCapability;
use webrtc::track::track_local::track_local_static_sample::TrackLocalStaticSample;
use webrtc::track::track_local::TrackLocal;

/// Real `webrtc-rs` v0.12 peer connection matching Skydive's `BUNDLE 0 1 2` media layout
/// and pre-negotiated `dcid = 0` ordered SCTP DataChannel.
pub struct WebRtcNativePeer {
    peer_connection: Arc<RTCPeerConnection>,
    data_channel: Arc<RTCDataChannel>,
    inbound_rx: AsyncMutex<mpsc::Receiver<String>>,
    open: Arc<AtomicBool>,
    stats: Arc<Mutex<ChannelStats>>,
    ice_gather_poll_ms: u64,
}

impl WebRtcNativePeer {
    pub async fn new(settings: &TransportSettings) -> Result<Self, TransportError> {
        let mut media_engine = MediaEngine::default();
        media_engine
            .register_default_codecs()
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;

        let mut registry = Registry::new();
        registry = register_default_interceptors(registry, &mut media_engine)
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;

        let api = APIBuilder::new()
            .with_media_engine(media_engine)
            .with_interceptor_registry(registry)
            .build();

        let peer_connection = Arc::new(
            api.new_peer_connection(RTCConfiguration::default())
                .await
                .map_err(|err| TransportError::WebRtc(err.to_string()))?,
        );

        // m=audio (mid:0) Opus 48kHz stereo
        let audio_track = Arc::new(TrackLocalStaticSample::new(
            RTCRtpCodecCapability {
                mime_type: MIME_TYPE_OPUS.to_string(),
                clock_rate: 48_000,
                channels: 2,
                ..Default::default()
            },
            "skydive-audio".to_string(),
            "skydive-stream".to_string(),
        ));
        peer_connection
            .add_track(Arc::clone(&audio_track) as Arc<dyn TrackLocal + Send + Sync>)
            .await
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;

        // m=video (mid:1) H.264 90kHz profile-level-id=42e01f
        let video_track = Arc::new(TrackLocalStaticSample::new(
            RTCRtpCodecCapability {
                mime_type: MIME_TYPE_H264.to_string(),
                clock_rate: 90_000,
                sdp_fmtp_line:
                    "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f"
                        .to_string(),
                ..Default::default()
            },
            "skydive-video".to_string(),
            "skydive-stream".to_string(),
        ));
        peer_connection
            .add_track(Arc::clone(&video_track) as Arc<dyn TrackLocal + Send + Sync>)
            .await
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;

        // m=application (mid:2) pre-negotiated ordered SCTP DataChannel dcid=0, empty label.
        let dc_init = RTCDataChannelInit {
            ordered: Some(settings.dc_ordered),
            negotiated: Some(settings.dc_id),
            ..Default::default()
        };
        let data_channel = peer_connection
            .create_data_channel("", Some(dc_init))
            .await
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;

        let (inbound_tx, inbound_rx) = mpsc::channel::<String>(256);
        let open = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Mutex::new(ChannelStats::new(
            settings.dc_id,
            settings.dc_ordered,
        )));

        let open_on_open = Arc::clone(&open);
        let stats_on_open = Arc::clone(&stats);
        data_channel.on_open(Box::new(move || {
            open_on_open.store(true, Ordering::Release);
            stats_on_open.lock().channel_open_at_ms = Some(now_ntp_ms());
            Box::pin(async {})
        }));

        let open_on_close = Arc::clone(&open);
        data_channel.on_close(Box::new(move || {
            open_on_close.store(false, Ordering::Release);
            Box::pin(async {})
        }));

        data_channel.on_message(Box::new(move |msg: DataChannelMessage| {
            let tx = inbound_tx.clone();
            Box::pin(async move {
                if msg.data.len() <= MAX_DATA_CHANNEL_EVENT_BYTES {
                    if let Ok(text) = String::from_utf8(msg.data.to_vec()) {
                        let _ = tx.send(text).await;
                    }
                }
            })
        }));

        Ok(Self {
            peer_connection,
            data_channel,
            inbound_rx: AsyncMutex::new(inbound_rx),
            open,
            stats,
            ice_gather_poll_ms: settings.ice_gather_poll_ms.max(1),
        })
    }

    /// Creates a non-trickle SDP offer, polling ICE gathering every `ice_gather_poll_ms` (20 ms).
    pub async fn create_offer_sdp(&self, timeout: Duration) -> Result<String, TransportError> {
        let offer = self
            .peer_connection
            .create_offer(None)
            .await
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;
        self.peer_connection
            .set_local_description(offer)
            .await
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;

        let poll_interval = Duration::from_millis(self.ice_gather_poll_ms);
        let deadline = tokio::time::Instant::now() + timeout;
        while tokio::time::Instant::now() < deadline {
            if self.peer_connection.ice_gathering_state() == RTCIceGatheringState::Complete {
                break;
            }
            tokio::time::sleep(poll_interval).await;
        }

        let local = self
            .peer_connection
            .local_description()
            .await
            .ok_or_else(|| TransportError::WebRtc("missing local SDP after gathering".into()))?;
        Ok(local.sdp)
    }

    /// Applies the remote SDP answer to complete DTLS/ICE/SCTP negotiation.
    pub async fn set_answer_sdp(&self, answer_sdp: &str) -> Result<(), TransportError> {
        let answer = RTCSessionDescription::answer(answer_sdp.to_string())
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;
        self.peer_connection
            .set_remote_description(answer)
            .await
            .map_err(|err| TransportError::WebRtc(err.to_string()))
    }
}

#[async_trait]
impl EventChannel for WebRtcNativePeer {
    async fn send_client_event(&self, event: &ClientEvent) -> Result<(), TransportError> {
        if !self.open.load(Ordering::Acquire) {
            return Err(TransportError::ChannelClosed);
        }
        let encoded = encode_event(event)?;
        let len = encoded.len() as u64;
        self.data_channel
            .send_text(encoded)
            .await
            .map_err(|err| TransportError::WebRtc(err.to_string()))?;
        let mut stats = self.stats.lock();
        stats.sent_messages += 1;
        stats.sent_bytes += len;
        Ok(())
    }

    async fn recv_server_event(&self) -> Result<Option<ServerEvent>, TransportError> {
        let maybe_raw = {
            let mut rx = self.inbound_rx.lock().await;
            rx.recv().await
        };
        let Some(raw) = maybe_raw else {
            return Ok(None);
        };
        let event = decode_server_event(&raw)?;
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
        let _ = self.data_channel.close().await;
        self.peer_connection
            .close()
            .await
            .map_err(|err| TransportError::WebRtc(err.to_string()))
    }

    fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    fn stats(&self) -> ChannelStats {
        self.stats.lock().clone()
    }
}
