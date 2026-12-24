use std::fmt;
use std::pin::Pin;
use std::str::FromStr;
use std::task::{Context, Poll};

use async_trait::async_trait;
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use skydive_protocol::{
    CommandUpdate, Point2D, ReasoningEffort, RiskCategory, SafetyOutcome, SessionConfig,
};
use tokio::sync::mpsc;

use crate::auth::{load_codex_auth, EnvCredentials};
use crate::mock::MockSkydiveProvider;
use crate::openai_compat::OpenAiCompatProvider;
use crate::realtime::RealtimeWsProvider;
use crate::ProviderError;

/// Supported AI provider vendors matching the Freefall/DeskDive/Skydive ecosystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderVendor {
    Mock,
    OpenAi,
    OpenAiRealtime,
    Gemini,
    GeminiLive,
    DeepSeek,
    OpenRouter,
    Ollama,
    LmStudio,
    Vllm,
    OpenAiCompatible,
    ChatGpt,
}

impl ProviderVendor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mock => "mock",
            Self::OpenAi => "openai",
            Self::OpenAiRealtime => "openai-realtime",
            Self::Gemini => "gemini",
            Self::GeminiLive => "gemini-live",
            Self::DeepSeek => "deepseek",
            Self::OpenRouter => "openrouter",
            Self::Ollama => "ollama",
            Self::LmStudio => "lmstudio",
            Self::Vllm => "vllm",
            Self::OpenAiCompatible => "openai-compatible",
            Self::ChatGpt => "chatgpt",
        }
    }

    pub fn is_realtime(self) -> bool {
        matches!(self, Self::OpenAiRealtime | Self::GeminiLive)
    }

    pub fn requires_oauth(self) -> bool {
        matches!(self, Self::ChatGpt)
    }

    pub fn default_base_url(self) -> Option<&'static str> {
        match self {
            Self::Mock => None,
            Self::OpenAi => Some("https://api.openai.com/v1"),
            Self::OpenAiRealtime => Some("wss://api.openai.com/v1/realtime"),
            Self::Gemini => Some("https://generativelanguage.googleapis.com/v1beta/openai"),
            Self::GeminiLive => Some(
                "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
            ),
            Self::DeepSeek => Some("https://api.deepseek.com"),
            Self::OpenRouter => Some("https://openrouter.ai/api/v1"),
            Self::Ollama => Some("http://127.0.0.1:11434/v1"),
            Self::LmStudio => Some("http://127.0.0.1:1234/v1"),
            Self::Vllm => Some("http://127.0.0.1:8000/v1"),
            Self::OpenAiCompatible => None,
            Self::ChatGpt => Some("https://chatgpt.com/backend-api/codex"),
        }
    }
}

impl fmt::Display for ProviderVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ProviderVendor {
    type Err = ProviderError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mock" => Ok(Self::Mock),
            "openai" => Ok(Self::OpenAi),
            "openai-realtime" => Ok(Self::OpenAiRealtime),
            "gemini" | "google" => Ok(Self::Gemini),
            "gemini-live" => Ok(Self::GeminiLive),
            "deepseek" => Ok(Self::DeepSeek),
            "openrouter" => Ok(Self::OpenRouter),
            "ollama" => Ok(Self::Ollama),
            "lmstudio" => Ok(Self::LmStudio),
            "vllm" => Ok(Self::Vllm),
            "openai-compatible" => Ok(Self::OpenAiCompatible),
            "chatgpt" => Ok(Self::ChatGpt),
            other => Err(ProviderError::InvalidSpec(format!(
                "unknown provider vendor: {other}"
            ))),
        }
    }
}

/// Parsed `vendor:model` specification (with optional `base_url|model` syntax for custom servers).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderSpec {
    pub vendor: ProviderVendor,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
}

impl ProviderSpec {
    pub fn new(vendor: ProviderVendor, model: impl Into<String>) -> Self {
        Self {
            vendor,
            model: model.into(),
            base_url: None,
        }
    }

    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Parses strings such as `mock:demo`, `openai:gpt-6.1-terra`,
    /// `openai-realtime:gpt-realtime-2.1`, `gemini-live:gemini-4-live`,
    /// `deepseek:deepseek-flash`, `ollama:llava:13b`, or
    /// `openai-compatible:http://127.0.0.1:9000/v1|my-vision-model`.
    pub fn parse(raw: &str) -> Result<Self, ProviderError> {
        let trimmed = raw.trim();
        let (vendor_raw, rest) = trimmed.split_once(':').ok_or_else(|| {
            ProviderError::InvalidSpec(format!("expected 'vendor:model' format, got '{trimmed}'"))
        })?;
        let vendor = ProviderVendor::from_str(vendor_raw)?;
        let rest = rest.trim();
        if rest.is_empty() {
            return Err(ProviderError::InvalidSpec(format!(
                "missing model name for vendor '{vendor}'"
            )));
        }

        let (base_url, mut model) = if let Some((left, right)) = rest.split_once('|') {
            let left = left.trim();
            let right = right.trim();
            if left.starts_with("http://")
                || left.starts_with("https://")
                || left.starts_with("ws://")
                || left.starts_with("wss://")
            {
                if right.is_empty() {
                    return Err(ProviderError::InvalidSpec(format!(
                        "missing model name after base URL for vendor '{vendor}'"
                    )));
                }
                (
                    Some(left.trim_end_matches('/').to_string()),
                    right.to_string(),
                )
            } else {
                (None, rest.to_string())
            }
        } else {
            (None, rest.to_string())
        };

        if vendor == ProviderVendor::DeepSeek
            && matches!(
                base_url.as_deref(),
                None | Some("https://api.deepseek.com") | Some("https://api.deepseek.com/v1")
            )
            && matches!(
                model.to_ascii_lowercase().as_str(),
                "deepseek-v4.1-flash-1214" | "deepseek-v4.1-flash"
            )
        {
            model = "deepseek-flash".into();
        }
        Ok(Self {
            vendor,
            model,
            base_url,
        })
    }

    pub fn effective_base_url(&self, env: &EnvCredentials) -> Option<String> {
        if let Some(ref custom) = self.base_url {
            return Some(custom.clone());
        }
        if self.vendor == ProviderVendor::Ollama {
            if let Some(ref url) = env.ollama_base_url {
                return Some(url.trim_end_matches('/').to_string());
            }
        }
        if self.vendor == ProviderVendor::Gemini {
            if let Some(ref url) = env.gemini_base_url {
                return Some(url.trim_end_matches('/').to_string());
            }
        }
        self.vendor.default_base_url().map(str::to_string)
    }

    pub fn supports_streaming_vision(&self) -> bool {
        self.vendor != ProviderVendor::DeepSeek
            || matches!(
                self.model.as_str(),
                "deepseek-flash"
                    | "deepseek-v4-flash"
                    | "deepseek-v4-flash-vision-exp"
                    | "deepseek-v4.1-flash"
                    | "deepseek-v4.1-flash-1214"
            )
    }

    pub fn is_realtime(&self) -> bool {
        self.vendor.is_realtime()
    }

    pub fn requires_oauth(&self) -> bool {
        self.vendor.requires_oauth()
    }
}

impl fmt::Display for ProviderSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.base_url {
            Some(url) => write!(f, "{}:{}|{}", self.vendor, url, self.model),
            None => write!(f, "{}:{}", self.vendor, self.model),
        }
    }
}

impl FromStr for ProviderSpec {
    type Err = ProviderError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Encoded image format for turn frame attachments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageFormat {
    Jpeg,
    Png,
}

impl ImageFormat {
    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Jpeg => "image/jpeg",
            Self::Png => "image/png",
        }
    }
}

/// Base64-encoded screenshot frame attached to a model turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameAttachment {
    pub data_base64: String,
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
}

impl FrameAttachment {
    pub fn data_url(&self) -> String {
        format!(
            "data:{};base64,{}",
            self.format.mime_type(),
            self.data_base64
        )
    }
}

/// Input payload for a single provider turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelTurnInput {
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameAttachment>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub picture_width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub picture_height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cursor_pos: Option<Point2D>,
    #[serde(default)]
    pub held_modifiers: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture_ntp_ms: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: ReasoningEffort,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub custom_instructions: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_config: Option<SessionConfig>,
}

impl Default for ModelTurnInput {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            frame: None,
            picture_width: None,
            picture_height: None,
            cursor_pos: None,
            held_modifiers: Vec::new(),
            capture_ntp_ms: None,
            reasoning_effort: ReasoningEffort::High,
            custom_instructions: None,
            session_config: None,
        }
    }
}

impl ModelTurnInput {
    pub fn from_prompt(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Default::default()
        }
    }

    pub fn effective_picture_size(&self) -> (u32, u32) {
        if let (Some(w), Some(h)) = (self.picture_width, self.picture_height) {
            return (w, h);
        }
        if let Some(ref f) = self.frame {
            return (f.width, f.height);
        }
        (1920, 1080)
    }
}

/// Streaming events yielded by any `ModelProvider`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ModelStreamEvent {
    Command(CommandUpdate),
    TextDelta(String),
    ToolCall {
        call_id: String,
        name: String,
        arguments: Value,
    },
    SafetyNotice {
        check_id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        category: Option<RiskCategory>,
        #[serde(skip_serializing_if = "Option::is_none")]
        outcome: Option<SafetyOutcome>,
        #[serde(skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    Done {
        input_tokens: u64,
        output_tokens: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        first_token_ms: Option<f64>,
    },
}

pub type ModelEventStream =
    Pin<Box<dyn Stream<Item = Result<ModelStreamEvent, ProviderError>> + Send>>;

/// Unified trait implemented by offline mocks, HTTP SSE adapters, and Realtime WebSocket adapters.
#[async_trait]
pub trait ModelProvider: Send + Sync {
    fn name(&self) -> &str;
    fn supports_streaming_vision(&self) -> bool;
    fn realtime(&self) -> Option<&RealtimeWsProvider> {
        None
    }
    async fn stream_turn(&self, input: ModelTurnInput) -> Result<ModelEventStream, ProviderError>;
}

/// Instantiates the appropriate `ModelProvider` for `spec` using `env` and (for `chatgpt:*`)
/// the read-only Codex OAuth loader.
pub fn build_provider(
    spec: &ProviderSpec,
    env: &EnvCredentials,
) -> Result<Box<dyn ModelProvider>, ProviderError> {
    build_provider_with_options(spec, env, None, None)
}

/// Instantiates a `ModelProvider` with optional explicit API key override and HTTP/HTTPS proxy URL.
pub fn build_provider_with_options(
    spec: &ProviderSpec,
    env: &EnvCredentials,
    api_key_override: Option<&str>,
    proxy_url: Option<&str>,
) -> Result<Box<dyn ModelProvider>, ProviderError> {
    let resolved_key = api_key_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| env.api_key_for(spec.vendor));

    match spec.vendor {
        ProviderVendor::Mock => Ok(Box::new(MockSkydiveProvider::new(spec.model.clone()))),
        ProviderVendor::ChatGpt => {
            let base_url = spec
                .effective_base_url(env)
                .ok_or_else(|| ProviderError::InvalidSpec("missing base URL for chatgpt".into()))?;
            if Some(base_url.trim_end_matches('/')) != spec.vendor.default_base_url() {
                return Err(ProviderError::InvalidSpec(
                    "ChatGPT account login requires the official Codex endpoint".into(),
                ));
            }
            let auth = load_codex_auth()?;
            let provider = OpenAiCompatProvider::new_with_proxy(
                spec.clone(),
                base_url,
                Some(auth.access_token),
                proxy_url,
            )?
            .with_chatgpt_account_id(auth.chatgpt_account_id);
            Ok(Box::new(provider))
        }
        ProviderVendor::OpenAi
        | ProviderVendor::Gemini
        | ProviderVendor::DeepSeek
        | ProviderVendor::OpenRouter => {
            let api_key = resolved_key.ok_or_else(|| {
                ProviderError::Auth(format!(
                    "missing API key for provider '{}' (configure in GUI or set env var)",
                    spec.vendor
                ))
            })?;
            let base_url = spec.effective_base_url(env).ok_or_else(|| {
                ProviderError::InvalidSpec(format!("missing base URL for '{}'", spec.vendor))
            })?;
            Ok(Box::new(OpenAiCompatProvider::new_with_proxy(
                spec.clone(),
                base_url,
                Some(api_key.to_string()),
                proxy_url,
            )?))
        }
        ProviderVendor::Ollama
        | ProviderVendor::LmStudio
        | ProviderVendor::Vllm
        | ProviderVendor::OpenAiCompatible => {
            let base_url = spec.effective_base_url(env).ok_or_else(|| {
                ProviderError::InvalidSpec(format!(
                    "provider '{}' requires a base URL (use '{}:https://host/v1|model')",
                    spec.vendor, spec.vendor
                ))
            })?;
            Ok(Box::new(OpenAiCompatProvider::new_with_proxy(
                spec.clone(),
                base_url,
                resolved_key.map(str::to_string),
                proxy_url,
            )?))
        }
        ProviderVendor::OpenAiRealtime | ProviderVendor::GeminiLive => {
            let api_key = resolved_key.ok_or_else(|| {
                ProviderError::Auth(format!(
                    "missing API key for realtime provider '{}'",
                    spec.vendor
                ))
            })?;
            let ws_url = spec.effective_base_url(env).ok_or_else(|| {
                ProviderError::InvalidSpec(format!("missing WebSocket URL for '{}'", spec.vendor))
            })?;
            Ok(Box::new(RealtimeWsProvider::new(
                spec.clone(),
                ws_url,
                api_key.to_string(),
            )?))
        }
    }
}

/// Lightweight `futures_util::Stream` adapter over a bounded Tokio `mpsc::Receiver`.
pub(crate) struct ChannelStream<T> {
    rx: mpsc::Receiver<T>,
}

impl<T> ChannelStream<T> {
    pub(crate) fn new(rx: mpsc::Receiver<T>) -> Self {
        Self { rx }
    }
}

impl<T> Stream for ChannelStream<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_vendor_spec() {
        let cases = [
            ("mock:demo", ProviderVendor::Mock, "demo", None),
            (
                "openai:gpt-6.1-terra",
                ProviderVendor::OpenAi,
                "gpt-6.1-terra",
                None,
            ),
            (
                "openai-realtime:gpt-realtime-2.1",
                ProviderVendor::OpenAiRealtime,
                "gpt-realtime-2.1",
                None,
            ),
            (
                "gemini-live:gemini-4-live",
                ProviderVendor::GeminiLive,
                "gemini-4-live",
                None,
            ),
            (
                "deepseek:deepseek-flash",
                ProviderVendor::DeepSeek,
                "deepseek-flash",
                None,
            ),
            (
                "openrouter:anthropic/claude-sonnet-4",
                ProviderVendor::OpenRouter,
                "anthropic/claude-sonnet-4",
                None,
            ),
            (
                "ollama:qwen2.5-vl:7b",
                ProviderVendor::Ollama,
                "qwen2.5-vl:7b",
                None,
            ),
            (
                "lmstudio:qwen-vl-local",
                ProviderVendor::LmStudio,
                "qwen-vl-local",
                None,
            ),
            (
                "vllm:org/vision-model",
                ProviderVendor::Vllm,
                "org/vision-model",
                None,
            ),
            (
                "openai-compatible:http://127.0.0.1:8080/v1|custom-vl",
                ProviderVendor::OpenAiCompatible,
                "custom-vl",
                Some("http://127.0.0.1:8080/v1"),
            ),
            (
                "chatgpt:gpt-6.1-terra",
                ProviderVendor::ChatGpt,
                "gpt-6.1-terra",
                None,
            ),
        ];

        for (raw, vendor, model, url) in cases {
            let spec = ProviderSpec::parse(raw).unwrap();
            assert_eq!(spec.vendor, vendor, "vendor mismatch for {raw}");
            assert_eq!(spec.model, model, "model mismatch for {raw}");
            assert_eq!(spec.base_url.as_deref(), url, "url mismatch for {raw}");
            assert_eq!(spec.to_string(), raw);
        }
    }

    #[test]
    fn rejects_invalid_specs() {
        assert!(ProviderSpec::parse("no-colon").is_err());
        assert!(ProviderSpec::parse("openai:").is_err());
        assert!(ProviderSpec::parse("unknown:model").is_err());
        assert!(ProviderSpec::parse("openai-compatible:http://localhost:8000/v1|").is_err());
    }
}
