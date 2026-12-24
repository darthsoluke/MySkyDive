use crate::channel::SdpAnswerBuilder;
use crate::reservation::CACHE_EXPIRES_AT_HEADER;
use crate::TransportError;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use chrono::{Duration as ChronoDuration, Utc};
use serde_json::Value;
use skydive_protocol::{
    SessionConfig, SignalingAnswerResponse, SignalingSessionId, TransportAnswer, WireError,
    MAX_OFFER_BYTES,
};
use std::net::SocketAddr;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use uuid::Uuid;

/// Configuration for the built-in loopback `/realtime/sd` signaling server.
#[derive(Debug, Clone)]
pub struct LocalGatewayConfig {
    pub bind_addr: SocketAddr,
    pub cache_ttl: Duration,
    pub answer_ip: String,
    pub answer_port: u16,
}

impl Default for LocalGatewayConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:0".parse().expect("valid loopback addr"),
            cache_ttl: Duration::from_secs(60),
            answer_ip: "127.0.0.1".to_string(),
            answer_port: 34_780,
        }
    }
}

/// Handle to a running loopback `axum` signaling server.
pub struct LocalSignalingServer {
    pub addr: SocketAddr,
    pub endpoint_url: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl LocalSignalingServer {
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for LocalSignalingServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

#[derive(Clone)]
struct GatewayState {
    cache_ttl: Duration,
    answer_ip: String,
    answer_port: u16,
}

/// Starts a loopback `axum` signaling server exposing `POST /realtime/sd` on an ephemeral port.
pub async fn start_local_signaling_server() -> Result<LocalSignalingServer, TransportError> {
    start_local_signaling_server_with_config(LocalGatewayConfig::default()).await
}

/// Starts a loopback `axum` signaling server using custom configuration.
pub async fn start_local_signaling_server_with_config(
    config: LocalGatewayConfig,
) -> Result<LocalSignalingServer, TransportError> {
    let listener = TcpListener::bind(config.bind_addr).await?;
    let addr = listener.local_addr()?;
    let endpoint_url = format!("http://{addr}/realtime/sd");

    let state = GatewayState {
        cache_ttl: config.cache_ttl,
        answer_ip: config.answer_ip,
        answer_port: config.answer_port,
    };

    let app = Router::new()
        .route("/realtime/sd", post(handle_realtime_sd))
        .with_state(state);

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await;
    });

    Ok(LocalSignalingServer {
        addr,
        endpoint_url,
        shutdown_tx: Some(shutdown_tx),
        task: Some(task),
    })
}

async fn handle_realtime_sd(
    State(state): State<GatewayState>,
    body: axum::body::Bytes,
) -> Response {
    let payload: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(err) => {
            return bad_request(
                "invalid_json",
                format!("request body is not valid JSON: {err}"),
                None,
            );
        }
    };

    let Some(transport) = payload.get("transport").and_then(Value::as_object) else {
        return bad_request(
            "missing_transport",
            "missing required 'transport' object".into(),
            Some("transport".into()),
        );
    };

    match transport.get("type").and_then(Value::as_str) {
        Some("webrtc") => {}
        Some(other) => {
            return bad_request(
                "invalid_transport_type",
                format!("unsupported transport.type '{other}'; expected 'webrtc'"),
                Some("transport.type".into()),
            );
        }
        None => {
            return bad_request(
                "missing_transport_type",
                "missing required 'transport.type' field".into(),
                Some("transport.type".into()),
            );
        }
    }

    match transport.get("dcid").and_then(Value::as_u64) {
        Some(0) => {}
        Some(other) => {
            return bad_request(
                "invalid_dcid",
                format!("unsupported transport.dcid '{other}'; expected pre-negotiated dcid 0"),
                Some("transport.dcid".into()),
            );
        }
        None => {
            return bad_request(
                "missing_dcid",
                "missing required 'transport.dcid' field (must be 0)".into(),
                Some("transport.dcid".into()),
            );
        }
    }

    match transport.get("sdp").and_then(Value::as_str) {
        Some(sdp) if sdp.is_empty() => {
            return bad_request(
                "empty_sdp",
                "transport.sdp must not be empty".into(),
                Some("transport.sdp".into()),
            );
        }
        Some(sdp) if sdp.len() > MAX_OFFER_BYTES => {
            return bad_request(
                "sdp_too_large",
                format!("transport.sdp exceeds {MAX_OFFER_BYTES} bytes"),
                Some("transport.sdp".into()),
            );
        }
        Some(_) => {}
        None => {
            return bad_request(
                "missing_sdp",
                "missing required 'transport.sdp' field".into(),
                Some("transport.sdp".into()),
            );
        }
    }

    let Some(session_val) = payload.get("session") else {
        return bad_request(
            "missing_session",
            "missing required 'session' object".into(),
            Some("session".into()),
        );
    };

    let session: SessionConfig = match serde_json::from_value(session_val.clone()) {
        Ok(cfg) => cfg,
        Err(err) => {
            return bad_request(
                "invalid_session",
                format!("invalid session configuration: {err}"),
                Some("session".into()),
            );
        }
    };

    if session.session_type != "skydive" {
        return bad_request(
            "invalid_session_type",
            format!("unsupported session.type '{}'; expected 'skydive'", session.session_type),
            Some("session.type".into()),
        );
    }

    let session_id = session
        .id
        .unwrap_or_else(|| format!("skydive_ses_{}", Uuid::new_v4().simple()));
    let sdp_answer = SdpAnswerBuilder::new()
        .ip(&state.answer_ip)
        .port(state.answer_port)
        .build();

    let ttl = ChronoDuration::from_std(state.cache_ttl)
        .unwrap_or_else(|_| ChronoDuration::seconds(60));
    let expires_at = (Utc::now() + ttl).to_rfc3339();

    let response_body = SignalingAnswerResponse {
        session: SignalingSessionId { id: session_id },
        transport: TransportAnswer {
            transport_type: "webrtc".to_string(),
            sdp: sdp_answer,
        },
    };

    let mut headers = HeaderMap::new();
    if let Ok(val) = HeaderValue::from_str(&expires_at) {
        headers.insert(CACHE_EXPIRES_AT_HEADER, val);
    }

    (StatusCode::CREATED, headers, Json(response_body)).into_response()
}

fn bad_request(code: &str, message: String, param: Option<String>) -> Response {
    let wire = WireError {
        error_type: "invalid_request_error".to_string(),
        code: code.to_string(),
        message,
        param,
    };
    (StatusCode::BAD_REQUEST, Json(wire)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel::{validate_sdp_bundle_order, SdpOfferBuilder};
    use crate::config::{ProxyConfig, TransportSettings};
    use crate::signaling::{SignalingAuth, SignalingClient, SignalingErrorKind};
    use serde_json::json;
    use skydive_protocol::{SignalingOfferRequest, TransportOffer};

    #[tokio::test]
    async fn gateway_accepts_valid_offer_and_rejects_invalid_requests() {
        let server = start_local_signaling_server().await.unwrap();
        let settings = TransportSettings::with_endpoint(&server.endpoint_url);
        let client = SignalingClient::new(
            settings,
            &ProxyConfig::direct(),
            SignalingAuth::new("test-token").with_account_id("acct-test"),
            Duration::from_secs(5),
        )
        .unwrap();

        // 1. Valid offer -> 201 + OpenAI-Cache-Expires-At + valid ice-lite SDP answer
        let offer = SignalingOfferRequest {
            session: SessionConfig::default(),
            transport: TransportOffer {
                transport_type: "webrtc".to_string(),
                dcid: 0,
                sdp: SdpOfferBuilder::new().build(),
                instant_connect: Some(true),
            },
        };
        let (answer, reservation) = client.send_offer(&offer).await.unwrap();
        assert!(answer.session.id.starts_with("skydive_ses_"));
        assert_eq!(answer.transport.transport_type, "webrtc");
        assert!(answer.transport.sdp.contains("a=ice-lite"));
        assert!(answer.transport.sdp.contains("a=setup:active"));
        validate_sdp_bundle_order(&answer.transport.sdp).unwrap();

        let res = reservation.expect("expected reservation from OpenAI-Cache-Expires-At");
        assert!(res.is_fresh());
        assert_eq!(res.session_id, answer.session.id);

        // 2. Invalid transport.type -> 400 WireError
        let bad_type = serde_json::to_vec(&json!({
            "session": SessionConfig::default(),
            "transport": {
                "type": "websocket",
                "dcid": 0,
                "sdp": SdpOfferBuilder::new().build()
            }
        }))
        .unwrap();
        let err = client.send_raw_offer(bad_type).await.unwrap_err();
        match err {
            TransportError::SignalingRejected {
                status,
                kind,
                code,
                param,
                ..
            } => {
                assert_eq!(status, 400);
                assert_eq!(kind, SignalingErrorKind::BadRequest);
                assert_eq!(code, "invalid_transport_type");
                assert_eq!(param.as_deref(), Some("transport.type"));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        // 3. Missing dcid -> 400 WireError
        let missing_dcid = serde_json::to_vec(&json!({
            "session": SessionConfig::default(),
            "transport": {
                "type": "webrtc",
                "sdp": SdpOfferBuilder::new().build()
            }
        }))
        .unwrap();
        let err = client.send_raw_offer(missing_dcid).await.unwrap_err();
        match err {
            TransportError::SignalingRejected {
                status,
                code,
                param,
                ..
            } => {
                assert_eq!(status, 400);
                assert_eq!(code, "missing_dcid");
                assert_eq!(param.as_deref(), Some("transport.dcid"));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        server.shutdown().await;
    }
}
