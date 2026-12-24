use crate::commands::{CommandResult, CommandUpdate};
use crate::error::ProtocolError;
use crate::session::SessionConfig;
use crate::MAX_DATA_CHANNEL_EVENT_BYTES;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InputSource {
    Typed,
    #[serde(rename = "spoken_summary")]
    SpokenSummary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SafetyOutcome {
    Allowed,
    Blocked,
    Cancelled,
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskCategory {
    Biological,
    Cybersecurity,
    Misalignment,
    AutoReview,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionCloseReason {
    ServerClosed,
    ClientClosed,
    Expired,
    ProtocolError,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireError {
    #[serde(rename = "type")]
    pub error_type: String,
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub param: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryRecord {
    #[serde(rename = "type")]
    pub record_type: String,
    pub observed_at_ntp_ms: u64,
    pub data: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameTelemetryMetrics {
    pub input_video_queued_ts: Option<u64>,
    pub video_queue_to_send_ms: Option<f64>,
    pub input_frame_received_ts: Option<u64>,
    pub input_frame_enqueued_ts: Option<u64>,
    pub polling_for_input_frame_ms: Option<f64>,
    pub wait_to_inject_ms: Option<f64>,
    pub input_prepare_ms: Option<f64>,
    pub input_frame_injected_ts: Option<u64>,
    pub n_input_embeddings: Option<u32>,
    pub engine_first_token_received_ts: Option<u64>,
    pub inter_token_latency_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameTokenTotals {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// Client -> Server events over pre-negotiated SCTP DataChannel `dcid = 0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ClientEvent {
    #[serde(rename = "input.text.append")]
    InputTextAppend {
        event_id: String,
        text: String,
        source: InputSource,
        #[serde(skip_serializing_if = "Option::is_none")]
        submission_id: Option<String>,
    },
    #[serde(rename = "computer.command.results")]
    ComputerCommandResults {
        event_id: String,
        results: Vec<CommandResult>,
        #[serde(default)]
        held_modifiers: Vec<String>,
    },
    #[serde(rename = "computer.input.nack")]
    ComputerInputNack {
        event_id: String,
        observed_at_ntp_ms: u64,
        code: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        command_id: Option<String>,
        message: String,
        #[serde(default)]
        held_modifiers: Vec<String>,
    },
    #[serde(rename = "tool.result.submit")]
    ToolResultSubmit {
        event_id: String,
        call_id: String,
        status: String,
        output: String,
    },
    #[serde(rename = "audio_clear")]
    AudioClear {},
    #[serde(rename = "telemetry.report")]
    TelemetryReport {
        event_id: String,
        records: Vec<TelemetryRecord>,
    },
    #[serde(rename = "memory.history.page")]
    MemoryHistoryPage {
        event_id: String,
        origin_revision: u64,
        page_index: u32,
        items: Vec<Value>,
        has_more: bool,
    },
    #[serde(rename = "memory.attachment.chunk")]
    MemoryAttachmentChunk {
        event_id: String,
        transfer_id: String,
        attachment_id: String,
        index: u32,
        count: u32,
        data: String,
    },
    #[serde(rename = "memory.attachment.unavailable")]
    MemoryAttachmentUnavailable {
        event_id: String,
        transfer_id: String,
        attachment_id: String,
    },
}

/// All 17 Server -> Client event types on `SkydiveEvents/1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerEvent {
    #[serde(rename = "session.created")]
    SessionCreated {
        event_id: String,
        session: SessionConfig,
    },
    #[serde(rename = "session.closed")]
    SessionClosed {
        #[serde(skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        reason: SessionCloseReason,
    },
    #[serde(rename = "error")]
    Error {
        #[serde(skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        error: WireError,
    },
    #[serde(rename = "input.accepted")]
    InputAccepted {
        #[serde(skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        client_event_id: String,
        delivery: String,
    },
    #[serde(rename = "computer.commands")]
    ComputerCommands {
        #[serde(skip_serializing_if = "Option::is_none")]
        event_id: Option<String>,
        batch_seq: u64,
        updates: Vec<CommandUpdate>,
    },
    #[serde(rename = "computer.label.updated")]
    ComputerLabelUpdated {
        label_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        text: Option<String>,
    },
    #[serde(rename = "computer.safety.started")]
    ComputerSafetyStarted {
        check_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        category: Option<RiskCategory>,
    },
    #[serde(rename = "computer.safety.finished")]
    ComputerSafetyFinished {
        check_id: String,
        outcome: SafetyOutcome,
        #[serde(skip_serializing_if = "Option::is_none")]
        explanation: Option<String>,
    },
    #[serde(rename = "computer.inspect.started")]
    ComputerInspectStarted { input_video_capture_ntp_ms: u64 },
    #[serde(rename = "tool.call")]
    ToolCall {
        call_id: String,
        name: String,
        arguments: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        input_video_capture_ntp_ms: Option<u64>,
    },
    #[serde(rename = "telemetry.frame")]
    TelemetryFrame {
        frame_id: String,
        input_video_capture_ntp_ms: u64,
        metrics: FrameTelemetryMetrics,
        frame_token_totals: FrameTokenTotals,
    },
    #[serde(rename = "memory.history.request")]
    MemoryHistoryRequest {
        origin_revision: u64,
        page_index: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        stream: Option<String>,
    },
    #[serde(rename = "memory.attachment.request")]
    MemoryAttachmentRequest {
        transfer_id: String,
        attachment_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        update_id: Option<String>,
    },
    #[serde(rename = "memory.attachment.chunk")]
    MemoryAttachmentChunk {
        transfer_id: String,
        attachment_id: String,
        index: u32,
        count: u32,
        data: String,
    },
    #[serde(rename = "memory.attachment.unavailable")]
    MemoryAttachmentUnavailable {
        transfer_id: String,
        attachment_id: String,
    },
    #[serde(rename = "memory.update")]
    MemoryUpdate {
        update: Value,
        state_revision: u64,
    },
    #[serde(rename = "memory.update.chunk")]
    MemoryUpdateChunk { chunk: Value },
}

pub fn encode_event<T: Serialize>(event: &T) -> Result<String, ProtocolError> {
    let encoded = serde_json::to_string(event)?;
    if encoded.len() > MAX_DATA_CHANNEL_EVENT_BYTES {
        return Err(ProtocolError::EventTooLarge {
            actual: encoded.len(),
            limit: MAX_DATA_CHANNEL_EVENT_BYTES,
        });
    }
    Ok(encoded)
}

pub fn decode_server_event(raw: &str) -> Result<ServerEvent, ProtocolError> {
    if raw.len() > MAX_DATA_CHANNEL_EVENT_BYTES {
        return Err(ProtocolError::EventTooLarge {
            actual: raw.len(),
            limit: MAX_DATA_CHANNEL_EVENT_BYTES,
        });
    }
    Ok(serde_json::from_str(raw)?)
}

pub fn decode_client_event(raw: &str) -> Result<ClientEvent, ProtocolError> {
    if raw.len() > MAX_DATA_CHANNEL_EVENT_BYTES {
        return Err(ProtocolError::EventTooLarge {
            actual: raw.len(),
            limit: MAX_DATA_CHANNEL_EVENT_BYTES,
        });
    }
    Ok(serde_json::from_str(raw)?)
}

/// Returns current UNIX epoch wall clock converted to NTP milliseconds.
pub fn now_ntp_ms() -> u64 {
    const NTP_EPOCH_OFFSET_SECS: u64 = 2_208_988_800;
    let ms = chrono::Utc::now().timestamp_millis().max(0) as u64;
    ms + NTP_EPOCH_OFFSET_SECS * 1_000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_safety_events() {
        let ev = ServerEvent::ComputerSafetyFinished {
            check_id: "chk_1".into(),
            outcome: SafetyOutcome::Blocked,
            explanation: Some("risky payment".into()),
        };
        let encoded = encode_event(&ev).unwrap();
        let decoded = decode_server_event(&encoded).unwrap();
        assert_eq!(ev, decoded);
    }

    #[test]
    fn oversized_event_is_rejected() {
        let huge = "x".repeat(MAX_DATA_CHANNEL_EVENT_BYTES + 10);
        let ev = ClientEvent::InputTextAppend {
            event_id: "ev_1".into(),
            text: huge,
            source: InputSource::Typed,
            submission_id: None,
        };
        let err = encode_event(&ev).unwrap_err();
        assert!(matches!(err, ProtocolError::EventTooLarge { .. }));
    }

    #[test]
    fn audio_clear_needs_no_event_id() {
        let parsed = decode_client_event(r#"{"type":"audio_clear"}"#).unwrap();
        assert_eq!(parsed, ClientEvent::AudioClear {});
    }
}
