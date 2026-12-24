use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use skydive_protocol::{CursorSpeedPreset, ReasoningEffort, SleepMode};
use skydive_providers::{load_env_credentials, ProviderSpec, ProviderVendor};
use uuid::Uuid;

pub const PORTABLE_CONFIG_FILENAME: &str = "myskydive.portable.json";

/// All 12 supported model provider vendors in display order.
pub const ALL_VENDORS: &[ProviderVendor] = &[
    ProviderVendor::Gemini,
    ProviderVendor::GeminiLive,
    ProviderVendor::OpenRouter,
    ProviderVendor::OpenAi,
    ProviderVendor::OpenAiRealtime,
    ProviderVendor::ChatGpt,
    ProviderVendor::DeepSeek,
    ProviderVendor::Ollama,
    ProviderVendor::LmStudio,
    ProviderVendor::Vllm,
    ProviderVendor::OpenAiCompatible,
    ProviderVendor::Mock,
];

/// A single editable, portable provider profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderProfile {
    pub id: String,
    pub label: String,
    pub vendor: ProviderVendor,
    pub model: String,
    /// Optional base URL override (e.g. custom Gemini relay, Ollama LAN URL, OpenAI-compatible gateway).
    #[serde(default)]
    pub base_url: String,
    /// Optional API key (if empty, falls back to the corresponding environment variable).
    #[serde(default)]
    pub api_key: String,
    /// Optional HTTP/HTTPS proxy URL (e.g. `http://127.0.0.1:7897`).
    #[serde(default)]
    pub proxy_url: String,
    #[serde(default)]
    pub notes: String,
}

impl ProviderProfile {
    pub fn to_provider_spec(&self) -> Result<ProviderSpec> {
        let model = self.model.trim();
        let raw = if self.base_url.trim().is_empty() {
            format!("{}:{}", self.vendor, model)
        } else {
            format!(
                "{}:{}|{}",
                self.vendor,
                self.base_url.trim().trim_end_matches('/'),
                model
            )
        };
        ProviderSpec::parse(&raw).map_err(|e| anyhow::anyhow!(e))
    }

    pub fn env_var_hint(&self) -> &'static str {
        match self.vendor {
            ProviderVendor::Gemini | ProviderVendor::GeminiLive => {
                "GEMINI_API_KEY / GOOGLE_API_KEY"
            }
            ProviderVendor::OpenAi | ProviderVendor::OpenAiRealtime => "OPENAI_API_KEY",
            ProviderVendor::OpenRouter => "OPENROUTER_API_KEY",
            ProviderVendor::DeepSeek => "DEEPSEEK_API_KEY",
            ProviderVendor::OpenAiCompatible => "OPENAI_COMPATIBLE_API_KEY",
            ProviderVendor::ChatGpt => "CODEX_HOME/auth.json (Codex OAuth)",
            ProviderVendor::Ollama => "OLLAMA_BASE_URL (Local, No Key)",
            ProviderVendor::LmStudio | ProviderVendor::Vllm => "Local Server (Optional Key)",
            ProviderVendor::Mock => "Offline Built-in Demo (No Key)",
        }
    }

    pub fn has_effective_credential(&self) -> bool {
        if !self.api_key.trim().is_empty() {
            return true;
        }
        let env = load_env_credentials();
        match self.vendor {
            ProviderVendor::Mock
            | ProviderVendor::Ollama
            | ProviderVendor::LmStudio
            | ProviderVendor::Vllm => true,
            ProviderVendor::ChatGpt => {
                skydive_providers::default_codex_auth_path().is_ok_and(|p| p.is_file())
            }
            other => env.api_key_for(other).is_some(),
        }
    }

    pub fn default_presets() -> Vec<Self> {
        vec![
            Self {
                id: "gemini-4-neon-direct".into(),
                label: "Gemini 4 Neon (Google AI Studio)".into(),
                vendor: ProviderVendor::Gemini,
                model: "gemini-4-neon".into(),
                base_url: "https://generativelanguage.googleapis.com/v1beta/openai".into(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "官方 Google AI Studio OpenAI 兼容流式视觉接口；填写 GEMINI_API_KEY 或设置环境变量即可使用。".into(),
            },
            Self {
                id: "gemini-4-neon-openrouter".into(),
                label: "Gemini 4 Neon (OpenRouter)".into(),
                vendor: ProviderVendor::OpenRouter,
                model: "google/gemini-4-neon".into(),
                base_url: "https://openrouter.ai/api/v1".into(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "通过 OpenRouter 单 Key 调用 google/gemini-4-neon。".into(),
            },
            Self {
                id: "gemini-4-neon-relay".into(),
                label: "Gemini 4 Neon (自定义中转/网关)".into(),
                vendor: ProviderVendor::OpenAiCompatible,
                model: "gemini-4-neon".into(),
                base_url: "https://your-gateway.example.com/v1".into(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "兼容 OneAPI / NewAPI / Vertex 代理或任意自建 OpenAI 协议网关。".into(),
            },
            Self {
                id: "gemini-4-live".into(),
                label: "Gemini 4 Live (Realtime WS)".into(),
                vendor: ProviderVendor::GeminiLive,
                model: "gemini-4-live".into(),
                base_url: String::new(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "全双工 WebSocket 实时音视频流会话（1 fps 屏幕变化门控）。".into(),
            },
            Self {
                id: "openai-gpt-6-1-terra".into(),
                label: "OpenAI GPT-6.1 Terra".into(),
                vendor: ProviderVendor::OpenAi,
                model: "gpt-6.1-terra".into(),
                base_url: "https://api.openai.com/v1".into(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "OpenAI 官方视觉主力模型（Skydive 同款底座）。".into(),
            },
            Self {
                id: "chatgpt-codex-oauth".into(),
                label: "ChatGPT 订阅 (Codex OAuth)".into(),
                vendor: ProviderVendor::ChatGpt,
                model: "gpt-6.1-terra".into(),
                base_url: String::new(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "只读复用本机 ~/.codex/auth.json 登录态，无需 API Key。".into(),
            },
            Self {
                id: "deepseek-flash".into(),
                label: "DeepSeek V4.1 Flash 1214".into(),
                vendor: ProviderVendor::DeepSeek,
                model: "deepseek-flash".into(),
                base_url: "https://api.deepseek.com".into(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "官方 deepseek-flash · 视觉输入 / SSE 流式指令 · 关闭思考。".into(),
            },
            Self {
                id: "ollama-qwen3-vl".into(),
                label: "Ollama 本地 (Qwen3-VL 2B 离线)".into(),
                vendor: ProviderVendor::Ollama,
                model: "qwen3-vl:2b-instruct".into(),
                base_url: "http://127.0.0.1:11434/v1".into(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "完全本地离线视觉操控，数据不出本机，零 API 费用。".into(),
            },
            Self {
                id: "lmstudio-local".into(),
                label: "LM Studio 本地".into(),
                vendor: ProviderVendor::LmStudio,
                model: "qwen3-vl-4b".into(),
                base_url: "http://127.0.0.1:1234/v1".into(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "连接本机或局域网 LM Studio OpenAI 兼容服务。".into(),
            },
            Self {
                id: "vllm-local".into(),
                label: "vLLM / SGLang 自建".into(),
                vendor: ProviderVendor::Vllm,
                model: "Qwen/Qwen3.5-4B".into(),
                base_url: "http://127.0.0.1:8000/v1".into(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "支持 Qwen3.5 / Qwen4 3:1 Gated DeltaNet + MTP 高吞吐自托管服务。".into(),
            },
            Self {
                id: "mock-demo".into(),
                label: "Offline Mock Demo (离线演示)".into(),
                vendor: ProviderVendor::Mock,
                model: "demo".into(),
                base_url: String::new(),
                api_key: String::new(),
                proxy_url: String::new(),
                notes: "内置零 Key 离线 Skydive 大脑，可用于安全测试与演示。".into(),
            },
        ]
    }

    pub fn new_custom(vendor: ProviderVendor) -> Self {
        Self {
            id: format!("custom-{}", Uuid::new_v4().simple()),
            label: format!("Custom {}", vendor.as_str()),
            vendor,
            model: match vendor {
                ProviderVendor::Gemini => "gemini-4-neon".into(),
                ProviderVendor::GeminiLive => "gemini-4-live".into(),
                ProviderVendor::OpenRouter => "google/gemini-4-neon".into(),
                ProviderVendor::OpenAi => "gpt-6.1-terra".into(),
                ProviderVendor::OpenAiRealtime => "gpt-realtime-2.1".into(),
                ProviderVendor::DeepSeek => "deepseek-flash".into(),
                ProviderVendor::Ollama => "qwen3-vl:2b-instruct".into(),
                _ => "model".into(),
            },
            base_url: vendor.default_base_url().unwrap_or("").to_string(),
            api_key: String::new(),
            proxy_url: String::new(),
            notes: String::new(),
        }
    }
}

/// Complete portable GUI configuration persisted as JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuiConfig {
    pub active_profile_id: String,
    pub profiles: Vec<ProviderProfile>,
    pub live_mode: bool,
    pub show_overlay: bool,
    pub dark_mode: bool,
    pub portable_mode: bool,
    pub inspect_hd_preview: bool,
    pub max_steps: usize,
    pub step_delay_ms: u64,
    pub jpeg_quality: u8,
    pub cursor_preset: CursorSpeedPreset,
    pub sleep_mode: SleepMode,
    pub reasoning_effort: ReasoningEffort,
    pub custom_instructions: String,
    pub gateway_port: u16,
    pub mcp_port: u16,
    pub mcp_bearer_token: String,
}

impl Default for GuiConfig {
    fn default() -> Self {
        let presets = ProviderProfile::default_presets();
        let active_id = "deepseek-flash".to_owned();
        Self {
            active_profile_id: active_id,
            profiles: presets,
            live_mode: false,
            show_overlay: true,
            dark_mode: true,
            portable_mode: false,
            inspect_hd_preview: false,
            max_steps: 12,
            step_delay_ms: 0,
            jpeg_quality: 78,
            cursor_preset: CursorSpeedPreset::Balanced,
            sleep_mode: SleepMode::ElapsedCredit,
            reasoning_effort: ReasoningEffort::High,
            custom_instructions: String::new(),
            gateway_port: 18765,
            mcp_port: 18766,
            mcp_bearer_token: format!("skd_{}", Uuid::new_v4().simple()),
        }
    }
}

impl GuiConfig {
    pub fn deepseek(&self) -> Option<&ProviderProfile> {
        self.profiles.iter().find(|p| {
            p.vendor == ProviderVendor::DeepSeek
                && p.model == "deepseek-flash"
                && matches!(
                    p.base_url.trim_end_matches('/'),
                    "" | "https://api.deepseek.com" | "https://api.deepseek.com/v1"
                )
        })
    }

    pub fn configure_deepseek(&mut self, key: String) {
        let mut preset = ProviderProfile::default_presets()
            .into_iter()
            .find(|p| p.vendor == ProviderVendor::DeepSeek)
            .unwrap();
        if let Some(old) = self.deepseek() {
            preset.id = old.id.clone();
            preset.proxy_url = old.proxy_url.clone();
        } else if self.profiles.iter().any(|p| p.id == preset.id) {
            preset.id = Uuid::new_v4().to_string();
        }
        self.active_profile_id = preset.id.clone();
        preset.api_key = key;
        self.profiles.retain(|p| p.id != preset.id);
        self.profiles.insert(0, preset);
        self.step_delay_ms = 0;
        self.live_mode = false;
    }

    // Share the Google credential only between the two first-party Google endpoints.
    pub fn for_connection(&self, profile: &ProviderProfile) -> ProviderProfile {
        let mut connection = profile.clone();
        if profile.vendor == ProviderVendor::GeminiLive
            && profile.api_key.is_empty()
            && (profile.base_url.is_empty()
                || Some(profile.base_url.as_str()) == ProviderVendor::GeminiLive.default_base_url())
        {
            if let Some(google) = self.profiles.iter().find(|p| {
                p.vendor == ProviderVendor::Gemini
                    && Some(p.base_url.as_str()) == ProviderVendor::Gemini.default_base_url()
                    && !p.api_key.is_empty()
            }) {
                connection.api_key = google.api_key.clone();
            }
        }
        connection
    }

    fn secrets(&mut self) -> impl Iterator<Item = &mut String> {
        self.profiles
            .iter_mut()
            .map(|p| &mut p.api_key)
            .chain(std::iter::once(&mut self.mcp_bearer_token))
    }

    pub fn portable_path_next_to_exe() -> Option<PathBuf> {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|dir| dir.join(PORTABLE_CONFIG_FILENAME)))
    }

    pub fn user_home_config_path() -> PathBuf {
        dirs::config_dir()
            .or_else(dirs::home_dir)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("myskydive")
            .join("config.json")
    }

    pub fn active_config_path(&self) -> PathBuf {
        if self.portable_mode {
            if let Some(p) = Self::portable_path_next_to_exe() {
                return p;
            }
        }
        Self::user_home_config_path()
    }

    /// Loads config with automatic portable detection (`myskydive.portable.json` next to exe wins).
    pub fn load_or_default() -> Result<(Self, PathBuf)> {
        if let Some(path) = Self::portable_path_next_to_exe().filter(|p| p.is_file()) {
            let mut cfg = Self::load_from_path(&path)?;
            cfg.portable_mode = true;
            return Ok((cfg, path));
        }
        let path = Self::user_home_config_path();
        let cfg = if path.exists() {
            Self::load_from_path(&path)?
        } else {
            Self::default()
        };
        Ok((cfg, path))
    }

    pub fn load_from_path(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        let mut cfg: Self = serde_json::from_str(&raw)?;
        #[cfg(not(windows))]
        anyhow::ensure!(
            !cfg.secrets().any(|s| s.starts_with("dpapi:")),
            "The configuration at {} contains Windows DPAPI secrets. Keep it on its original Windows account and configure credentials locally on this computer.",
            path.display()
        );
        #[cfg(windows)]
        for secret in cfg.secrets() {
            use base64::{engine::general_purpose::STANDARD, Engine};
            if let Some(value) = secret.strip_prefix("dpapi:") {
                *secret = String::from_utf8(skydive_safety_storage::unprotect_local_secret(
                    &STANDARD.decode(value)?,
                    None,
                )?)?;
            }
        }
        if cfg.profiles.is_empty() {
            cfg.profiles = ProviderProfile::default_presets();
        }
        if !cfg.profiles.iter().any(|p| p.id == cfg.active_profile_id) {
            cfg.active_profile_id = cfg.profiles[0].id.clone();
        }
        Ok(cfg)
    }

    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        #[cfg(windows)]
        let mut saved = self.clone();
        #[cfg(not(windows))]
        let saved = self;
        #[cfg(windows)]
        for secret in saved.secrets().filter(|s| !s.is_empty()) {
            use base64::{engine::general_purpose::STANDARD, Engine};
            let protected = skydive_safety_storage::protect_local_secret(secret.as_bytes(), None)?;
            *secret = format!("dpapi:{}", STANDARD.encode(protected));
        }
        let raw = serde_json::to_string_pretty(&saved)?;
        let pending = path.with_extension(format!("{}.tmp", Uuid::new_v4()));
        // Do not expose a plaintext temporary file while replacing a Unix configuration.
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        use std::io::Write;
        options.open(&pending)?.write_all(raw.as_bytes())?;
        std::fs::rename(&pending, path).with_context(|| format!("saving {}", path.display()))?;
        Ok(())
    }

    pub fn save(&self) -> Result<PathBuf> {
        let path = self.active_config_path();
        self.save_to_path(&path)?;
        Ok(path)
    }

    pub fn active_profile(&self) -> &ProviderProfile {
        self.profiles
            .iter()
            .find(|p| p.id == self.active_profile_id)
            .unwrap_or(&self.profiles[0])
    }

    pub fn active_profile_mut(&mut self) -> &mut ProviderProfile {
        let id = self.active_profile_id.clone();
        if let Some(idx) = self.profiles.iter().position(|p| p.id == id) {
            &mut self.profiles[idx]
        } else {
            &mut self.profiles[0]
        }
    }

    /// Exports portable JSON with all API keys and MCP bearer tokens safely redacted.
    pub fn export_redacted_json(&self) -> Result<String> {
        let mut copy = self.clone();
        for p in &mut copy.profiles {
            if !p.api_key.is_empty() {
                p.api_key = String::new();
            }
        }
        for p in &mut copy.profiles {
            if p.proxy_url.contains('@') {
                p.proxy_url.clear();
            }
            if p.base_url.contains('@') || p.base_url.contains('?') {
                p.base_url.clear();
            }
        }
        copy.mcp_bearer_token = "<SET_YOUR_TOKEN>".into();
        Ok(serde_json::to_string_pretty(&copy)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_default_presets_parse_to_valid_provider_specs() {
        let presets = ProviderProfile::default_presets();
        assert!(presets.len() >= 11);
        assert_eq!(presets[0].vendor, ProviderVendor::Gemini);
        assert_eq!(presets[0].model, "gemini-4-neon");
        for p in &presets {
            let spec = p
                .to_provider_spec()
                .unwrap_or_else(|e| panic!("preset '{}' failed: {e}", p.label));
            assert_eq!(spec.vendor, p.vendor);
            assert_eq!(spec.model, p.model);
        }
    }

    #[test]
    fn portable_config_roundtrip_and_redacted_export() {
        let mut cfg = GuiConfig::default();
        cfg.profiles[0].api_key = "super-secret-gemini-key".into();
        cfg.profiles[0].proxy_url = "http://127.0.0.1:7897".into();

        let redacted = cfg.export_redacted_json().unwrap();
        assert!(!redacted.contains("super-secret-gemini-key"));
        assert!(redacted.contains("gemini-4-neon"));
        assert!(redacted.contains("http://127.0.0.1:7897"));

        let tmp = std::env::temp_dir().join(format!("myskydive_gui_{}.json", Uuid::new_v4()));
        cfg.save_to_path(&tmp).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&tmp).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        #[cfg(windows)]
        assert!(!std::fs::read_to_string(&tmp)
            .unwrap()
            .contains("super-secret-gemini-key"));
        let loaded = GuiConfig::load_from_path(&tmp).unwrap();
        assert_eq!(loaded.profiles[0].api_key, cfg.profiles[0].api_key);
        assert_eq!(loaded.mcp_bearer_token, cfg.mcp_bearer_token);
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(loaded.active_profile_id, cfg.active_profile_id);
        assert_eq!(loaded.profiles[0].proxy_url, "http://127.0.0.1:7897");
    }

    #[test]
    fn deepseek_setup_preserves_other_profiles_and_keeps_secrets_local() {
        let mut cfg = GuiConfig::default();
        let other = cfg.profiles[0].clone();
        let n = cfg.profiles.len();
        cfg.configure_deepseek("test-first".into());
        cfg.configure_deepseek("test-second".into());
        assert_eq!(cfg.profiles.len(), n);
        assert!(cfg.profiles.contains(&other));
        assert_eq!(cfg.active_profile().api_key, "test-second");
        assert!(cfg
            .active_profile()
            .to_provider_spec()
            .unwrap()
            .supports_streaming_vision());
        assert!(!cfg.export_redacted_json().unwrap().contains("test-second"));
        cfg.active_profile_mut().base_url = "https://example.org".into();
        assert!(cfg.deepseek().is_none());
    }
}
