use std::net::SocketAddr;
use std::sync::Arc;

use async_trait::async_trait;
use axum::extract::State;
use axum::http::{header::AUTHORIZATION, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use skydive_protocol::{parse_command_line, SkydiveCommand};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

use crate::ProviderError;

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

pub const CANONICAL_MCP_TOOLS: &[&str] = &[
    "desktop_observe",
    "desktop_act",
    "overlay_annotate",
    "session_status",
    "session_resume",
    "session_stop",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum McpRunState {
    Running,
    Paused,
    Stopped,
}

/// Latest desktop observation exposed by `desktop_observe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DesktopObservation {
    pub frame_id: String,
    pub width: u32,
    pub height: u32,
    pub capture_ntp_ms: u64,
    pub cursor_pos: [f64; 2],
    pub active_window: String,
    pub state: McpRunState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_base64: Option<String>,
}

impl Default for DesktopObservation {
    fn default() -> Self {
        Self {
            frame_id: "frame_0".into(),
            width: 1920,
            height: 1080,
            capture_ntp_ms: 0,
            cursor_pos: [960.0, 540.0],
            active_window: "Desktop".into(),
            state: McpRunState::Running,
            frame_base64: None,
        }
    }
}

/// Session status snapshot exposed by `session_status`, `session_resume`, and `session_stop`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpSessionStatus {
    pub state: McpRunState,
    pub pending_local_confirm: bool,
    pub frames_observed: u64,
    pub commands_executed: u64,
    pub annotations_active: u64,
    pub safety_blocks: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pause_reason: Option<String>,
}

/// Host abstraction wired behind the MCP server (enforces local safety gates).
#[async_trait]
pub trait McpHost: Send + Sync {
    async fn observe(&self, include_frame: bool) -> Result<DesktopObservation, ProviderError>;
    async fn act(&self, commands: Vec<SkydiveCommand>) -> Result<Value, ProviderError>;
    async fn annotate(&self, commands: Vec<SkydiveCommand>) -> Result<Value, ProviderError>;
    async fn status(&self) -> Result<McpSessionStatus, ProviderError>;
    /// Resumes a paused session. Implementations MUST refuse to bypass a pending local confirm gate.
    async fn resume(&self) -> Result<McpSessionStatus, ProviderError>;
    async fn stop(&self) -> Result<McpSessionStatus, ProviderError>;
}

struct InMemoryHostState {
    run_state: McpRunState,
    pending_confirm: Option<String>,
    pause_reason: Option<String>,
    observation: DesktopObservation,
    executed_commands: Vec<SkydiveCommand>,
    annotations: Vec<SkydiveCommand>,
    frames_observed: u64,
    safety_blocks: u64,
}

/// Dry-run and test implementation of `McpHost` enforcing the local confirmation gate.
pub struct InMemoryMcpHost {
    state: Mutex<InMemoryHostState>,
}

impl Default for InMemoryMcpHost {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryMcpHost {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(InMemoryHostState {
                run_state: McpRunState::Running,
                pending_confirm: None,
                pause_reason: None,
                observation: DesktopObservation::default(),
                executed_commands: Vec::new(),
                annotations: Vec::new(),
                frames_observed: 1,
                safety_blocks: 0,
            }),
        }
    }

    pub fn set_observation(&self, obs: DesktopObservation) {
        let mut st = self.state.lock();
        st.observation = obs;
        st.frames_observed = st.frames_observed.saturating_add(1);
    }

    pub fn set_pending_confirm(&self, reason: impl Into<String>) {
        let reason = reason.into();
        let mut st = self.state.lock();
        st.run_state = McpRunState::Paused;
        st.pause_reason = Some(reason.clone());
        st.pending_confirm = Some(reason);
    }

    /// Local-only approval hook (intentionally NOT exposed as an MCP tool).
    pub fn approve_local_confirm(&self) {
        let mut st = self.state.lock();
        st.pending_confirm = None;
        if st.run_state == McpRunState::Paused {
            st.run_state = McpRunState::Running;
            st.pause_reason = None;
        }
    }

    pub fn pause(&self, reason: impl Into<String>) {
        let mut st = self.state.lock();
        st.run_state = McpRunState::Paused;
        st.pause_reason = Some(reason.into());
    }

    pub fn executed_commands(&self) -> Vec<SkydiveCommand> {
        self.state.lock().executed_commands.clone()
    }

    pub fn annotations(&self) -> Vec<SkydiveCommand> {
        self.state.lock().annotations.clone()
    }

    fn snapshot_status(st: &InMemoryHostState) -> McpSessionStatus {
        McpSessionStatus {
            state: st.run_state,
            pending_local_confirm: st.pending_confirm.is_some(),
            frames_observed: st.frames_observed,
            commands_executed: st.executed_commands.len() as u64,
            annotations_active: st.annotations.len() as u64,
            safety_blocks: st.safety_blocks,
            pause_reason: st.pause_reason.clone(),
        }
    }
}

#[async_trait]
impl McpHost for InMemoryMcpHost {
    async fn observe(&self, include_frame: bool) -> Result<DesktopObservation, ProviderError> {
        let st = self.state.lock();
        let mut obs = st.observation.clone();
        obs.state = st.run_state;
        if !include_frame {
            obs.frame_base64 = None;
        }
        Ok(obs)
    }

    async fn act(&self, commands: Vec<SkydiveCommand>) -> Result<Value, ProviderError> {
        let mut st = self.state.lock();
        if st.run_state == McpRunState::Stopped {
            return Err(ProviderError::InvalidState("session is stopped".into()));
        }
        if st.pending_confirm.is_some()
            && commands.iter().any(|c| {
                !matches!(
                    c,
                    SkydiveCommand::CancelConfirmation {} | SkydiveCommand::Stop {}
                )
            })
        {
            st.safety_blocks = st.safety_blocks.saturating_add(1);
            return Err(ProviderError::InvalidState(
                "local confirmation gate is active; action blocked".into(),
            ));
        }

        let mut accepted = Vec::with_capacity(commands.len());
        for cmd in commands {
            match &cmd {
                SkydiveCommand::Confirm { title, action, .. } => {
                    let reason = title
                        .clone()
                        .or_else(|| action.clone())
                        .unwrap_or_else(|| "confirmation required".into());
                    st.run_state = McpRunState::Paused;
                    st.pause_reason = Some(reason.clone());
                    st.pending_confirm = Some(reason);
                }
                SkydiveCommand::CancelConfirmation {} => {
                    st.pending_confirm = None;
                    st.pause_reason = None;
                    if st.run_state == McpRunState::Paused {
                        st.run_state = McpRunState::Running;
                    }
                }
                SkydiveCommand::Stop {} => {
                    st.run_state = McpRunState::Stopped;
                    st.pause_reason = Some("stopped by command".into());
                }
                _ => {}
            }
            accepted.push(cmd.command_type());
            st.executed_commands.push(cmd);
        }

        Ok(json!({
            "accepted": accepted.len(),
            "commands": accepted,
            "state": st.run_state,
            "pending_local_confirm": st.pending_confirm.is_some()
        }))
    }

    async fn annotate(&self, commands: Vec<SkydiveCommand>) -> Result<Value, ProviderError> {
        for cmd in &commands {
            if !cmd.is_overlay() {
                return Err(ProviderError::InvalidSpec(format!(
                    "command '{}' is not an overlay annotation",
                    cmd.command_type()
                )));
            }
        }
        let mut st = self.state.lock();
        let mut applied = 0usize;
        for cmd in commands {
            if matches!(cmd, SkydiveCommand::ClearAnnotations { .. }) {
                st.annotations.clear();
            } else {
                st.annotations.push(cmd);
            }
            applied += 1;
        }
        Ok(json!({
            "applied": applied,
            "annotations_active": st.annotations.len()
        }))
    }

    async fn status(&self) -> Result<McpSessionStatus, ProviderError> {
        Ok(Self::snapshot_status(&self.state.lock()))
    }

    async fn resume(&self) -> Result<McpSessionStatus, ProviderError> {
        let mut st = self.state.lock();
        if st.pending_confirm.is_some() {
            st.safety_blocks = st.safety_blocks.saturating_add(1);
            return Err(ProviderError::InvalidState(
                "cannot resume session: local confirmation gate cannot be bypassed via MCP".into(),
            ));
        }
        if st.run_state == McpRunState::Stopped {
            return Err(ProviderError::InvalidState(
                "cannot resume a stopped session".into(),
            ));
        }
        st.run_state = McpRunState::Running;
        st.pause_reason = None;
        Ok(Self::snapshot_status(&st))
    }

    async fn stop(&self) -> Result<McpSessionStatus, ProviderError> {
        let mut st = self.state.lock();
        st.run_state = McpRunState::Stopped;
        st.pause_reason = Some("stopped via MCP".into());
        Ok(Self::snapshot_status(&st))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: Some(result),
            error: None,
        }
    }

    fn err(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0".into(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data: None,
            }),
        }
    }
}

/// Returns the JSON Schema definitions for all 6 canonical Skydive MCP tools.
pub fn list_mcp_tools() -> Vec<Value> {
    vec![
        json!({
            "name": "desktop_observe",
            "description": "Return the latest captured desktop frame metadata and session state.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_frame": { "type": "boolean", "description": "Include base64 frame payload when available." }
                }
            }
        }),
        json!({
            "name": "desktop_act",
            "description": "Execute one or more Skydive DSL lines or JSON commands through the local safety gate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dsl": { "type": "string", "description": "Newline-separated Skydive DSL commands." },
                    "commands": { "type": "array", "description": "Structured SkydiveCommand JSON objects." }
                }
            }
        }),
        json!({
            "name": "overlay_annotate",
            "description": "Draw vector, glass platter, label, or ink annotations on the overlay without taking OS input.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dsl": { "type": "string", "description": "Newline-separated overlay DSL commands." },
                    "commands": { "type": "array", "description": "Structured overlay SkydiveCommand JSON objects." }
                }
            }
        }),
        json!({
            "name": "session_status",
            "description": "Return running/paused/stopped status, safety gate state, and counters.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "session_resume",
            "description": "Resume a paused session. Cannot bypass an active local confirmation gate.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "session_stop",
            "description": "Immediately stop the active Skydive session.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
    ]
}

/// Complete MCP JSON-RPC 2.0 server supporting stdio and bearer-authenticated loopback HTTP.
pub struct McpServer<H: McpHost> {
    host: Arc<H>,
}

impl<H: McpHost + 'static> McpServer<H> {
    pub fn new(host: Arc<H>) -> Self {
        Self { host }
    }

    pub async fn handle_json_line(&self, line: &str) -> Option<String> {
        let req: JsonRpcRequest = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(err) => {
                let resp = JsonRpcResponse::err(Value::Null, -32700, format!("parse error: {err}"));
                return serde_json::to_string(&resp).ok();
            }
        };
        let resp = self.handle_request(req).await?;
        serde_json::to_string(&resp).ok()
    }

    pub async fn handle_request(&self, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
        // JSON-RPC notifications omit `id` and expect no reply.
        let id = req.id?;

        if req.jsonrpc != "2.0" {
            return Some(JsonRpcResponse::err(
                id,
                -32600,
                "jsonrpc field must be '2.0'",
            ));
        }

        let params = req.params.unwrap_or_else(|| json!({}));
        let resp = match req.method.as_str() {
            "initialize" => JsonRpcResponse::ok(
                id,
                json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "skydive-mcp",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ),
            "ping" => JsonRpcResponse::ok(id, json!({})),
            "tools/list" => JsonRpcResponse::ok(id, json!({ "tools": list_mcp_tools() })),
            "tools/call" => self.handle_tools_call(id, params).await,
            other => JsonRpcResponse::err(id, -32601, format!("method not found: {other}")),
        };
        Some(resp)
    }

    async fn handle_tools_call(&self, id: Value, params: Value) -> JsonRpcResponse {
        let Some(name) = params.get("name").and_then(Value::as_str) else {
            return JsonRpcResponse::err(id, -32602, "tools/call requires string 'name'");
        };
        let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));

        let outcome: Result<Value, ProviderError> = match name {
            "desktop_observe" => {
                let include_frame = args
                    .get("include_frame")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.host
                    .observe(include_frame)
                    .await
                    .and_then(|o| serde_json::to_value(o).map_err(Into::into))
            }
            "desktop_act" => match parse_commands_arg(&args) {
                Ok(cmds) => self.host.act(cmds).await,
                Err(e) => Err(e),
            },
            "overlay_annotate" => match parse_commands_arg(&args) {
                Ok(cmds) => self.host.annotate(cmds).await,
                Err(e) => Err(e),
            },
            "session_status" => self
                .host
                .status()
                .await
                .and_then(|s| serde_json::to_value(s).map_err(Into::into)),
            "session_resume" => self
                .host
                .resume()
                .await
                .and_then(|s| serde_json::to_value(s).map_err(Into::into)),
            "session_stop" => self
                .host
                .stop()
                .await
                .and_then(|s| serde_json::to_value(s).map_err(Into::into)),
            other => {
                return JsonRpcResponse::err(id, -32602, format!("unknown tool: {other}"));
            }
        };

        match outcome {
            Ok(payload) => JsonRpcResponse::ok(
                id,
                json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string(&payload).unwrap_or_default()
                    }],
                    "structuredContent": payload,
                    "isError": false
                }),
            ),
            Err(err) => JsonRpcResponse::ok(
                id,
                json!({
                    "content": [{
                        "type": "text",
                        "text": err.to_string()
                    }],
                    "isError": true
                }),
            ),
        }
    }

    /// Serves newline-delimited JSON-RPC 2.0 MCP traffic over arbitrary async reader/writer.
    pub async fn serve_stdio<R, W>(&self, reader: R, mut writer: W) -> Result<(), ProviderError>
    where
        R: AsyncBufRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        let mut lines = reader.lines();
        while let Some(line) = lines.next_line().await? {
            if line.trim().is_empty() {
                continue;
            }
            if let Some(reply) = self.handle_json_line(&line).await {
                writer.write_all(reply.as_bytes()).await?;
                writer.write_all(b"\n").await?;
                writer.flush().await?;
            }
        }
        Ok(())
    }

    /// Runs the MCP server over process stdin/stdout.
    pub async fn run_stdio(&self) -> Result<(), ProviderError> {
        let stdin = BufReader::new(tokio::io::stdin());
        let stdout = tokio::io::stdout();
        self.serve_stdio(stdin, stdout).await
    }
}

struct HttpState<H: McpHost> {
    server: Arc<McpServer<H>>,
    bearer_token: Arc<String>,
}

impl<H: McpHost> Clone for HttpState<H> {
    fn clone(&self) -> Self {
        Self {
            server: Arc::clone(&self.server),
            bearer_token: Arc::clone(&self.bearer_token),
        }
    }
}

/// Builds an `axum::Router` exposing `POST /mcp` protected by mandatory Bearer authentication.
pub fn build_http_router<H: McpHost + 'static>(
    server: Arc<McpServer<H>>,
    bearer_token: impl Into<String>,
) -> Router {
    let state = HttpState {
        server,
        bearer_token: Arc::new(bearer_token.into()),
    };
    Router::new()
        .route("/mcp", post(handle_mcp_http::<H>))
        .with_state(state)
}

/// Binds and serves the MCP HTTP server strictly on `127.0.0.1:<port>` with mandatory Bearer auth.
pub async fn serve_http<H: McpHost + 'static>(
    server: Arc<McpServer<H>>,
    port: u16,
    bearer_token: impl Into<String>,
) -> Result<(), ProviderError> {
    bind_http(server,port,bearer_token).await?.await
}

pub async fn bind_http<H:McpHost+'static>(
    server:Arc<McpServer<H>>,port:u16,bearer_token:impl Into<String>
) -> Result<impl std::future::Future<Output=Result<(),ProviderError>> + Send, ProviderError> {
    let token = bearer_token.into();
    if token.trim().is_empty() {
        return Err(ProviderError::Auth(
            "MCP HTTP server requires a non-empty bearer token".into(),
        ));
    }
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let router = build_http_router(server, token);
    Ok(async move { axum::serve(listener, router).await?; Ok(()) })
}

async fn handle_mcp_http<H: McpHost + 'static>(
    State(state): State<HttpState<H>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if !check_bearer(&headers, &state.bearer_token) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "error": "missing or invalid bearer token" })),
        )
            .into_response();
    }
    let text = match std::str::from_utf8(&body) {
        Ok(s) => s,
        Err(_) => {
            let err = JsonRpcResponse::err(Value::Null, -32700, "parse error: invalid UTF-8");
            return (StatusCode::OK, Json(err)).into_response();
        }
    };
    let req: JsonRpcRequest = match serde_json::from_str(text) {
        Ok(r) => r,
        Err(e) => {
            let err = JsonRpcResponse::err(Value::Null, -32700, format!("parse error: {e}"));
            return (StatusCode::OK, Json(err)).into_response();
        }
    };
    match state.server.handle_request(req).await {
        Some(resp) => (StatusCode::OK, Json(resp)).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

fn check_bearer(headers: &HeaderMap, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    let Some(raw) = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Some(token) = raw.strip_prefix("Bearer ") else {
        return false;
    };
    constant_time_eq(token.as_bytes(), expected.as_bytes())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn parse_commands_arg(args: &Value) -> Result<Vec<SkydiveCommand>, ProviderError> {
    let mut out = Vec::new();
    if let Some(dsl) = args.get("dsl").and_then(Value::as_str) {
        for line in dsl.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                out.push(parse_command_line(trimmed)?);
            }
        }
    }
    if let Some(arr) = args.get("commands").and_then(Value::as_array) {
        for item in arr {
            let cmd: SkydiveCommand = serde_json::from_value(item.clone())?;
            out.push(cmd);
        }
    }
    if out.is_empty() {
        return Err(ProviderError::InvalidSpec(
            "expected non-empty 'dsl' string or 'commands' array".into(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn call_tool(
        server: &McpServer<InMemoryMcpHost>,
        id: i64,
        name: &str,
        arguments: Value,
    ) -> JsonRpcResponse {
        server
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: Some(json!(id)),
                method: "tools/call".into(),
                params: Some(json!({ "name": name, "arguments": arguments })),
            })
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn mcp_initialize_list_and_all_six_tools() {
        let host = Arc::new(InMemoryMcpHost::new());
        host.set_observation(DesktopObservation {
            frame_id: "f_42".into(),
            width: 1920,
            height: 1080,
            capture_ntp_ms: 123_456,
            cursor_pos: [400.0, 300.0],
            active_window: "Editor".into(),
            state: McpRunState::Running,
            frame_base64: Some("QUJD".into()),
        });
        let server = McpServer::new(host.clone());

        // initialize
        let init = server
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: Some(json!(1)),
                method: "initialize".into(),
                params: Some(json!({})),
            })
            .await
            .unwrap();
        assert_eq!(init.result.unwrap()["protocolVersion"], MCP_PROTOCOL_VERSION);

        // notification returns None
        assert!(server
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: None,
                method: "notifications/initialized".into(),
                params: None,
            })
            .await
            .is_none());

        // tools/list returns all 6 canonical tools
        let list = server
            .handle_request(JsonRpcRequest {
                jsonrpc: "2.0".into(),
                id: Some(json!(2)),
                method: "tools/list".into(),
                params: None,
            })
            .await
            .unwrap();
        let list_val = list.result.unwrap();
        let tool_names: Vec<&str> = list_val["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(tool_names, CANONICAL_MCP_TOOLS);

        // 1. desktop_observe
        let obs = call_tool(&server, 3, "desktop_observe", json!({ "include_frame": false })).await;
        let obs_res = obs.result.unwrap();
        assert_eq!(obs_res["isError"], false);
        assert_eq!(obs_res["structuredContent"]["frame_id"], "f_42");
        assert!(obs_res["structuredContent"].get("frame_base64").is_none());

        // 2. desktop_act
        let act = call_tool(
            &server,
            4,
            "desktop_act",
            json!({ "dsl": "move 100,200\nclick left" }),
        )
        .await;
        assert_eq!(act.result.unwrap()["structuredContent"]["accepted"], 2);
        assert_eq!(host.executed_commands().len(), 2);

        // 3. overlay_annotate
        let ann = call_tool(
            &server,
            5,
            "overlay_annotate",
            json!({ "dsl": "circle 50 60 20 red\nlabel 50 90 \"Target\"" }),
        )
        .await;
        assert_eq!(ann.result.unwrap()["structuredContent"]["annotations_active"], 2);
        // Non-overlay command rejected by overlay_annotate.
        let bad_ann = call_tool(&server, 6, "overlay_annotate", json!({ "dsl": "click left" })).await;
        assert_eq!(bad_ann.result.unwrap()["isError"], true);

        // 4. session_status
        let st = call_tool(&server, 7, "session_status", json!({})).await;
        assert_eq!(st.result.unwrap()["structuredContent"]["state"], "running");

        // 5. session_resume cannot bypass local confirm gate!
        host.set_pending_confirm("Confirm deleting project");
        let denied_resume = call_tool(&server, 8, "session_resume", json!({})).await;
        assert_eq!(denied_resume.result.unwrap()["isError"], true);
        let blocked_act = call_tool(&server, 9, "desktop_act", json!({ "dsl": "click left" })).await;
        assert_eq!(blocked_act.result.unwrap()["isError"], true);

        // Once local host clears confirm, resume succeeds.
        host.approve_local_confirm();
        host.pause("user paused");
        let ok_resume = call_tool(&server, 10, "session_resume", json!({})).await;
        let ok_res = ok_resume.result.unwrap();
        assert_eq!(ok_res["isError"], false);
        assert_eq!(ok_res["structuredContent"]["state"], "running");

        // 6. session_stop
        let stopped = call_tool(&server, 11, "session_stop", json!({})).await;
        assert_eq!(stopped.result.unwrap()["structuredContent"]["state"], "stopped");
    }

    #[tokio::test]
    async fn mcp_stdio_roundtrip() {
        let server = McpServer::new(Arc::new(InMemoryMcpHost::new()));
        let input = b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n";
        let mut output = Vec::new();
        server
            .serve_stdio(BufReader::new(&input[..]), &mut output)
            .await
            .unwrap();
        let text = String::from_utf8(output).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1);
        let resp: JsonRpcResponse = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(resp.id, json!(1));
        assert!(resp.error.is_none());
    }

    #[tokio::test]
    async fn mcp_http_enforces_bearer_auth() {
        let server = Arc::new(McpServer::new(Arc::new(InMemoryMcpHost::new())));
        let router = build_http_router(server, "test-secret-token");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let task = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/mcp");
        let body = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" });

        // Missing token -> 401
        let unauth = client.post(&url).json(&body).send().await.unwrap();
        assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Wrong token -> 401
        let wrong = client
            .post(&url)
            .bearer_auth("wrong-token")
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), reqwest::StatusCode::UNAUTHORIZED);

        // Valid token -> 200 with 6 tools
        let ok = client
            .post(&url)
            .bearer_auth("test-secret-token")
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), reqwest::StatusCode::OK);
        let val: Value = ok.json().await.unwrap();
        assert_eq!(val["result"]["tools"].as_array().unwrap().len(), 6);

        task.abort();
    }
}
