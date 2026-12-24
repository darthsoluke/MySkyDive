use crate::config::{build_http_client, ProxyConfig, TransportSettings};
use crate::reservation::{RtcReservation, CACHE_EXPIRES_AT_HEADER};
use crate::TransportError;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, AUTHORIZATION, CONTENT_TYPE, USER_AGENT};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use skydive_protocol::{
    SignalingAnswerResponse, SignalingOfferRequest, WireError, CLIENT_USER_AGENT,
    MAX_BOOTSTRAP_SESSION_BYTES, MAX_OFFER_BYTES,
};
use std::time::Duration;

pub const CHATGPT_ACCOUNT_ID_HEADER: &str = "ChatGPT-Account-ID";
pub const CLIENT_VERSION_HEADER: &str = "OAI-Client-Version";
pub const PRODUCT_SKU_HEADER: &str = "X-OpenAI-Product-Sku";
pub const PRODUCT_SKU_VALUE: &str = "aeon";

/// Known Skydive signaling error classifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalingErrorKind {
    Forbidden,
    ClientUpgradeRequired,
    ModelNotFound,
    BadRequest,
    Other,
}

impl SignalingErrorKind {
    pub fn from_wire(status: u16, code: &str) -> Self {
        match code {
            "forbidden" => Self::Forbidden,
            "client_upgrade_required" => Self::ClientUpgradeRequired,
            "model_not_found" => Self::ModelNotFound,
            _ if status == StatusCode::FORBIDDEN.as_u16() => Self::Forbidden,
            _ if status == StatusCode::BAD_REQUEST.as_u16() => Self::BadRequest,
            _ => Self::Other,
        }
    }
}

/// Authentication credentials attached to Skydive signaling requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignalingAuth {
    pub bearer_token: String,
    pub chatgpt_account_id: Option<String>,
}

impl SignalingAuth {
    pub fn new(bearer_token: impl Into<String>) -> Self {
        Self {
            bearer_token: bearer_token.into(),
            chatgpt_account_id: None,
        }
    }

    pub fn with_account_id(mut self, account_id: impl Into<String>) -> Self {
        self.chatgpt_account_id = Some(account_id.into());
        self
    }
}

#[derive(Debug, Deserialize)]
struct WireErrorEnvelope {
    error: WireError,
}

/// Validates offer SDP and bootstrap session byte limits before sending `POST /realtime/sd`.
pub fn validate_offer_request(request: &SignalingOfferRequest) -> Result<Vec<u8>, TransportError> {
    let sdp_len = request.transport.sdp.len();
    if sdp_len > MAX_OFFER_BYTES {
        return Err(TransportError::PayloadTooLarge {
            field: "transport.sdp",
            actual: sdp_len,
            limit: MAX_OFFER_BYTES,
        });
    }

    let session_bytes = serde_json::to_vec(&request.session)?;
    if session_bytes.len() > MAX_BOOTSTRAP_SESSION_BYTES {
        return Err(TransportError::PayloadTooLarge {
            field: "session",
            actual: session_bytes.len(),
            limit: MAX_BOOTSTRAP_SESSION_BYTES,
        });
    }

    Ok(serde_json::to_vec(request)?)
}

/// HTTP signaling client for Skydive (`POST /realtime/sd` and companion backend API endpoints).
#[derive(Debug, Clone)]
pub struct SignalingClient {
    http: Client,
    settings: TransportSettings,
    auth: SignalingAuth,
}

impl SignalingClient {
    pub fn new(
        settings: TransportSettings,
        proxy: &ProxyConfig,
        auth: SignalingAuth,
        timeout: Duration,
    ) -> Result<Self, TransportError> {
        let http = build_http_client(proxy, timeout)?;
        Ok(Self {
            http,
            settings,
            auth,
        })
    }

    pub fn with_http_client(
        http: Client,
        settings: TransportSettings,
        auth: SignalingAuth,
    ) -> Self {
        Self {
            http,
            settings,
            auth,
        }
    }

    pub fn settings(&self) -> &TransportSettings {
        &self.settings
    }

    pub fn build_standard_headers(&self) -> Result<HeaderMap, TransportError> {
        let mut headers = HeaderMap::new();

        let auth_val = HeaderValue::from_str(&format!("Bearer {}", self.auth.bearer_token))
            .map_err(|err| TransportError::InvalidHeader(format!("Authorization: {err}")))?;
        headers.insert(AUTHORIZATION, auth_val);

        if let Some(account_id) = &self.auth.chatgpt_account_id {
            let trimmed = account_id.trim();
            if !trimmed.is_empty() {
                let val = HeaderValue::from_str(trimmed).map_err(|err| {
                    TransportError::InvalidHeader(format!("{CHATGPT_ACCOUNT_ID_HEADER}: {err}"))
                })?;
                headers.insert(HeaderName::from_static("chatgpt-account-id"), val);
            }
        }

        headers.insert(USER_AGENT, HeaderValue::from_static(CLIENT_USER_AGENT));

        let client_ver = HeaderValue::from_str(&self.settings.client_version).map_err(|err| {
            TransportError::InvalidHeader(format!("{CLIENT_VERSION_HEADER}: {err}"))
        })?;
        headers.insert(HeaderName::from_static("oai-client-version"), client_ver);

        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        Ok(headers)
    }

    /// Sends a raw JSON payload to `POST /realtime/sd` (useful for testing error responses).
    pub async fn send_raw_offer(
        &self,
        body: Vec<u8>,
    ) -> Result<(SignalingAnswerResponse, Option<RtcReservation>), TransportError> {
        let headers = self.build_standard_headers()?;
        let response = self
            .http
            .post(&self.settings.endpoint_url)
            .headers(headers)
            .body(body)
            .send()
            .await?;

        let status = response.status();
        let cache_expires_header = response
            .headers()
            .get(CACHE_EXPIRES_AT_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());

        let payload = response.bytes().await?;

        if status.is_success() {
            let answer: SignalingAnswerResponse = serde_json::from_slice(&payload)?;
            let reservation =
                RtcReservation::from_response(answer.clone(), cache_expires_header.as_deref());
            return Ok((answer, reservation));
        }

        Err(parse_error_response(status, &payload))
    }

    /// Validates offer/session size limits and executes `POST /realtime/sd`.
    pub async fn send_offer(
        &self,
        request: &SignalingOfferRequest,
    ) -> Result<(SignalingAnswerResponse, Option<RtcReservation>), TransportError> {
        let body = validate_offer_request(request)?;
        self.send_raw_offer(body).await
    }

    /// Queries `GET /backend-api/wham/usage` using the signaling origin and standard headers.
    pub async fn fetch_usage(&self) -> Result<Value, TransportError> {
        let url = format!("{}/backend-api/wham/usage", self.settings.origin()?);
        let headers = self.build_standard_headers()?;
        self.get_json(&url, headers).await
    }

    /// Queries `GET /backend-api/tbo/primary` with `X-OpenAI-Product-Sku: aeon`.
    pub async fn fetch_tbo_primary(&self) -> Result<Value, TransportError> {
        let url = format!("{}/backend-api/tbo/primary", self.settings.origin()?);
        let mut headers = self.build_standard_headers()?;
        headers.insert(
            HeaderName::from_static("x-openai-product-sku"),
            HeaderValue::from_static(PRODUCT_SKU_VALUE),
        );
        self.get_json(&url, headers).await
    }

    async fn get_json(&self, url: &str, headers: HeaderMap) -> Result<Value, TransportError> {
        let response = self.http.get(url).headers(headers).send().await?;
        let status = response.status();
        let payload = response.bytes().await?;
        if status.is_success() {
            return Ok(serde_json::from_slice(&payload)?);
        }
        Err(parse_error_response(status, &payload))
    }
}

fn parse_error_response(status: StatusCode, payload: &[u8]) -> TransportError {
    let status_u16 = status.as_u16();
    let parsed_wire = serde_json::from_slice::<WireError>(payload)
        .ok()
        .or_else(|| {
            serde_json::from_slice::<WireErrorEnvelope>(payload)
                .ok()
                .map(|env| env.error)
        });

    if let Some(wire) = parsed_wire {
        let kind = SignalingErrorKind::from_wire(status_u16, &wire.code);
        return TransportError::SignalingRejected {
            status: status_u16,
            kind,
            code: wire.code,
            message: wire.message,
            param: wire.param,
        };
    }

    let raw_text = String::from_utf8_lossy(payload).into_owned();
    let kind = SignalingErrorKind::from_wire(status_u16, "");
    TransportError::SignalingRejected {
        status: status_u16,
        kind,
        code: format!("http_{status_u16}"),
        message: raw_text,
        param: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skydive_protocol::{SessionConfig, TransportOffer};

    #[test]
    fn standard_headers_match_skydive_wire_format() {
        let settings = TransportSettings::default();
        let auth = SignalingAuth::new("tok_123").with_account_id("acct_456");
        let client = SignalingClient::with_http_client(Client::new(), settings.clone(), auth);

        let headers = client.build_standard_headers().unwrap();
        assert_eq!(headers.get(AUTHORIZATION).unwrap(), "Bearer tok_123");
        assert_eq!(headers.get("chatgpt-account-id").unwrap(), "acct_456");
        assert_eq!(headers.get(USER_AGENT).unwrap(), CLIENT_USER_AGENT);
        assert_eq!(
            headers.get("oai-client-version").unwrap(),
            settings.client_version.as_str()
        );
        assert_eq!(headers.get(CONTENT_TYPE).unwrap(), "application/json");
    }

    #[test]
    fn rejects_oversized_sdp_offer() {
        let req = SignalingOfferRequest {
            session: SessionConfig::default(),
            transport: TransportOffer {
                transport_type: "webrtc".into(),
                dcid: 0,
                sdp: "a".repeat(MAX_OFFER_BYTES + 1),
                instant_connect: None,
            },
        };
        let err = validate_offer_request(&req).unwrap_err();
        assert!(matches!(
            err,
            TransportError::PayloadTooLarge {
                field: "transport.sdp",
                ..
            }
        ));
    }

    #[test]
    fn rejects_oversized_bootstrap_session() {
        let mut session = SessionConfig::default();
        session.context = Some("c".repeat(MAX_BOOTSTRAP_SESSION_BYTES + 1));
        let req = SignalingOfferRequest {
            session,
            transport: TransportOffer {
                transport_type: "webrtc".into(),
                dcid: 0,
                sdp: "v=0\r\n".into(),
                instant_connect: None,
            },
        };
        let err = validate_offer_request(&req).unwrap_err();
        assert!(matches!(
            err,
            TransportError::PayloadTooLarge {
                field: "session",
                ..
            }
        ));
    }

    #[test]
    fn classifies_known_signaling_error_codes() {
        assert_eq!(
            SignalingErrorKind::from_wire(403, "forbidden"),
            SignalingErrorKind::Forbidden
        );
        assert_eq!(
            SignalingErrorKind::from_wire(426, "client_upgrade_required"),
            SignalingErrorKind::ClientUpgradeRequired
        );
        assert_eq!(
            SignalingErrorKind::from_wire(404, "model_not_found"),
            SignalingErrorKind::ModelNotFound
        );
    }
}
