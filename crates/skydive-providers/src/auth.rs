use std::path::{Path, PathBuf};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::Deserialize;
use serde_json::Value;

use crate::provider::ProviderVendor;
use crate::ProviderError;

const OPENAI_AUTH_CLAIM: &str = "https://api.openai.com/auth";

/// Read-only Codex OAuth credentials loaded from `~/.codex/auth.json`.
///
/// The `Debug` implementation intentionally redacts the access token so secrets
/// are never written to logs or panic messages.
#[derive(Clone, PartialEq, Eq)]
pub struct CodexAuth {
    pub access_token: String,
    pub chatgpt_account_id: String,
    pub source_path: Option<PathBuf>,
}

impl std::fmt::Debug for CodexAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodexAuth")
            .field("access_token", &"[REDACTED]")
            .field("chatgpt_account_id", &self.chatgpt_account_id)
            .field("source_path", &self.source_path)
            .finish()
    }
}

/// Environment-sourced provider credentials and endpoints.
///
/// The `Debug` implementation redacts all API keys.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct EnvCredentials {
    pub openai_api_key: Option<String>,
    pub deepseek_api_key: Option<String>,
    pub openrouter_api_key: Option<String>,
    pub gemini_api_key: Option<String>,
    pub gemini_base_url: Option<String>,
    pub openai_compatible_api_key: Option<String>,
    pub ollama_base_url: Option<String>,
}

impl std::fmt::Debug for EnvCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnvCredentials")
            .field("openai_api_key", &redact_opt(&self.openai_api_key))
            .field("deepseek_api_key", &redact_opt(&self.deepseek_api_key))
            .field("openrouter_api_key", &redact_opt(&self.openrouter_api_key))
            .field("gemini_api_key", &redact_opt(&self.gemini_api_key))
            .field("gemini_base_url", &self.gemini_base_url)
            .field(
                "openai_compatible_api_key",
                &redact_opt(&self.openai_compatible_api_key),
            )
            .field("ollama_base_url", &self.ollama_base_url)
            .finish()
    }
}

impl EnvCredentials {
    /// Returns the API key associated with `vendor`, if one is configured.
    pub fn api_key_for(&self, vendor: ProviderVendor) -> Option<&str> {
        match vendor {
            ProviderVendor::OpenAi | ProviderVendor::OpenAiRealtime => {
                self.openai_api_key.as_deref()
            }
            ProviderVendor::DeepSeek => self.deepseek_api_key.as_deref(),
            ProviderVendor::OpenRouter => self.openrouter_api_key.as_deref(),
            ProviderVendor::Gemini | ProviderVendor::GeminiLive => self.gemini_api_key.as_deref(),
            ProviderVendor::OpenAiCompatible => self.openai_compatible_api_key.as_deref(),
            ProviderVendor::Mock
            | ProviderVendor::Ollama
            | ProviderVendor::LmStudio
            | ProviderVendor::Vllm
            | ProviderVendor::ChatGpt => None,
        }
    }
}

/// Reads supported provider environment variables without mutating process state.
pub fn load_env_credentials() -> EnvCredentials {
    EnvCredentials {
        openai_api_key: non_empty_env("OPENAI_API_KEY"),
        deepseek_api_key: non_empty_env("DEEPSEEK_API_KEY"),
        openrouter_api_key: non_empty_env("OPENROUTER_API_KEY"),
        gemini_api_key: non_empty_env("GEMINI_API_KEY").or_else(|| non_empty_env("GOOGLE_API_KEY")),
        gemini_base_url: non_empty_env("GEMINI_BASE_URL"),
        openai_compatible_api_key: non_empty_env("OPENAI_COMPATIBLE_API_KEY")
            .or_else(|| non_empty_env("OPENAI_API_KEY")),
        ollama_base_url: non_empty_env("OLLAMA_BASE_URL"),
    }
}

/// Codex uses CODEX_HOME when set, otherwise the user's .codex directory.
pub fn default_codex_auth_path() -> Result<PathBuf, ProviderError> {
    if let Some(dir) = std::env::var_os("CODEX_HOME").filter(|dir| !dir.is_empty()) {
        return Ok(PathBuf::from(dir).join("auth.json"));
    }
    let home = dirs::home_dir()
        .ok_or_else(|| ProviderError::Auth("could not resolve user home directory".into()))?;
    Ok(home.join(".codex").join("auth.json"))
}

/// Loads ChatGPT OAuth credentials from the Codex file store in strictly read-only mode.
///
/// Rejects API-key-only auth files when ChatGPT OAuth is requested. Never writes to disk
/// and never logs secret token values.
pub fn load_codex_auth() -> Result<CodexAuth, ProviderError> {
    let path = default_codex_auth_path()?;
    load_codex_auth_from_path(&path)
}

/// Loads ChatGPT OAuth credentials from an explicit file path in strictly read-only mode.
pub fn load_codex_auth_from_path(path: &Path) -> Result<CodexAuth, ProviderError> {
    let raw = std::fs::read_to_string(path).map_err(|err| {
        ProviderError::Auth(format!(
            "failed to read Codex auth file {}: {err}",
            path.display()
        ))
    })?;
    let mut auth = parse_codex_auth_json(&raw)?;
    auth.source_path = Some(path.to_path_buf());
    Ok(auth)
}

#[derive(Deserialize)]
struct RawCodexAuthFile {
    #[serde(default)]
    auth_mode: Option<String>,
    #[serde(default, rename = "OPENAI_API_KEY")]
    openai_api_key: Option<String>,
    #[serde(default)]
    tokens: Option<RawCodexTokens>,
}

#[derive(Deserialize)]
struct RawCodexTokens {
    #[serde(default)]
    access_token: Option<String>,
    #[serde(default)]
    id_token: Option<String>,
    #[serde(default)]
    account_id: Option<String>,
}

/// Parses the JSON content of a Codex `auth.json` file without performing any filesystem I/O.
pub fn parse_codex_auth_json(raw: &str) -> Result<CodexAuth, ProviderError> {
    let parsed: RawCodexAuthFile = serde_json::from_str(raw)
        .map_err(|err| ProviderError::Auth(format!("invalid Codex auth JSON: {err}")))?;

    if let Some(mode) = parsed.auth_mode.as_deref() {
        if mode.eq_ignore_ascii_case("apikey") || mode.eq_ignore_ascii_case("api_key") {
            return Err(ProviderError::Auth(
                "Codex auth file is in API-key-only mode; ChatGPT OAuth tokens are required".into(),
            ));
        }
    }

    let tokens = match parsed.tokens {
        Some(t) => t,
        None => {
            if parsed
                .openai_api_key
                .as_deref()
                .is_some_and(|k| !k.trim().is_empty())
            {
                return Err(ProviderError::Auth(
                    "Codex auth file only contains OPENAI_API_KEY; ChatGPT OAuth tokens are required"
                        .into(),
                ));
            }
            return Err(ProviderError::Auth(
                "Codex auth file does not contain OAuth tokens".into(),
            ));
        }
    };

    let access_token = tokens
        .access_token
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            if parsed
                .openai_api_key
                .as_deref()
                .is_some_and(|k| !k.trim().is_empty())
            {
                ProviderError::Auth(
                    "Codex auth file is API-key-only (missing tokens.access_token); ChatGPT OAuth is required"
                        .into(),
                )
            } else {
                ProviderError::Auth("Codex auth file is missing tokens.access_token".into())
            }
        })?;

    // Extract metadata claim from access_token first, then fall back to id_token or explicit account_id.
    let chatgpt_account_id = extract_chatgpt_account_id_from_jwt(&access_token)
        .ok()
        .or_else(|| {
            tokens
                .id_token
                .as_deref()
                .and_then(|t| extract_chatgpt_account_id_from_jwt(t).ok())
        })
        .or_else(|| {
            tokens
                .account_id
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .ok_or_else(|| {
            ProviderError::Auth(
                "could not extract chatgpt_account_id from JWT claim https://api.openai.com/auth"
                    .into(),
            )
        })?;

    Ok(CodexAuth {
        access_token,
        chatgpt_account_id,
        source_path: None,
    })
}

/// Decodes a JWT payload via base64url (without verifying the signature) and extracts
/// `claims["https://api.openai.com/auth"]["chatgpt_account_id"]`.
pub fn extract_chatgpt_account_id_from_jwt(jwt: &str) -> Result<String, ProviderError> {
    let mut parts = jwt.trim().split('.');
    let _header = parts
        .next()
        .ok_or_else(|| ProviderError::Auth("JWT missing header segment".into()))?;
    let payload_b64 = parts
        .next()
        .ok_or_else(|| ProviderError::Auth("JWT missing payload segment".into()))?;
    let _sig = parts
        .next()
        .ok_or_else(|| ProviderError::Auth("JWT missing signature segment".into()))?;
    if parts.next().is_some() {
        return Err(ProviderError::Auth("JWT contains unexpected extra segments".into()));
    }

    let trimmed_payload = payload_b64.trim_end_matches('=');
    let payload_bytes = URL_SAFE_NO_PAD
        .decode(trimmed_payload)
        .map_err(|_| ProviderError::Auth("JWT payload is not valid base64url".into()))?;
    let claims: Value = serde_json::from_slice(&payload_bytes)
        .map_err(|_| ProviderError::Auth("JWT payload is not valid JSON".into()))?;

    claims
        .get(OPENAI_AUTH_CLAIM)
        .and_then(|obj| obj.get("chatgpt_account_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .ok_or_else(|| {
            ProviderError::Auth(format!(
                "JWT payload missing {OPENAI_AUTH_CLAIM}.chatgpt_account_id claim"
            ))
        })
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn redact_opt(value: &Option<String>) -> &'static str {
    if value.is_some() {
        "[REDACTED]"
    } else {
        "<unset>"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_unsigned_jwt(claims: &Value) -> String {
        let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"none","typ":"JWT"}"#);
        let payload = URL_SAFE_NO_PAD.encode(serde_json::to_vec(claims).unwrap());
        format!("{header}.{payload}.sig")
    }

    #[test]
    fn extracts_chatgpt_account_id_from_jwt_claim() {
        let jwt = make_unsigned_jwt(&json!({
            "sub": "user-test-123",
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acct_demo_42"
            }
        }));
        assert_eq!(
            extract_chatgpt_account_id_from_jwt(&jwt).unwrap(),
            "acct_demo_42"
        );
    }

    #[test]
    fn parses_valid_codex_auth_json_and_redacts_debug() {
        let access = make_unsigned_jwt(&json!({
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acct_xyz_99"
            }
        }));
        let raw = json!({
            "tokens": {
                "access_token": access,
                "id_token": "unused"
            }
        })
        .to_string();

        let auth = parse_codex_auth_json(&raw).unwrap();
        assert_eq!(auth.chatgpt_account_id, "acct_xyz_99");
        let dbg = format!("{auth:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains(&access));
    }

    #[test]
    fn falls_back_to_id_token_claim_when_access_token_omits_it() {
        let access = make_unsigned_jwt(&json!({ "scope": "openid" }));
        let id = make_unsigned_jwt(&json!({
            "https://api.openai.com/auth": {
                "chatgpt_account_id": "acct_from_id_token"
            }
        }));
        let raw = json!({
            "tokens": {
                "access_token": access,
                "id_token": id
            }
        })
        .to_string();

        let auth = parse_codex_auth_json(&raw).unwrap();
        assert_eq!(auth.chatgpt_account_id, "acct_from_id_token");
    }

    #[test]
    fn rejects_api_key_only_mode() {
        let raw_key_only = json!({
            "OPENAI_API_KEY": "sk-test-placeholder-only"
        })
        .to_string();
        assert!(parse_codex_auth_json(&raw_key_only).is_err());

        let raw_mode = json!({
            "auth_mode": "api_key",
            "tokens": {
                "access_token": make_unsigned_jwt(&json!({
                    "https://api.openai.com/auth": { "chatgpt_account_id": "acct_1" }
                }))
            }
        })
        .to_string();
        assert!(parse_codex_auth_json(&raw_mode).is_err());
    }

    #[test]
    fn rejects_malformed_jwt() {
        assert!(extract_chatgpt_account_id_from_jwt("not-a-jwt").is_err());
        let no_claim = make_unsigned_jwt(&json!({ "sub": "abc" }));
        assert!(extract_chatgpt_account_id_from_jwt(&no_claim).is_err());
    }

    #[test]
    fn env_credentials_debug_redacts_secrets() {
        let creds = EnvCredentials {
            openai_api_key: Some("fake-openai-value".into()),
            deepseek_api_key: Some("fake-deepseek-value".into()),
            openrouter_api_key: None,
            gemini_api_key: Some("fake-gemini-value".into()),
            gemini_base_url: Some("https://generativelanguage.googleapis.com/v1beta/openai".into()),
            openai_compatible_api_key: Some("fake-compat-value".into()),
            ollama_base_url: Some("http://127.0.0.1:11434/v1".into()),
        };
        let dbg = format!("{creds:?}");
        assert!(!dbg.contains("fake-openai-value"));
        assert!(!dbg.contains("fake-deepseek-value"));
        assert!(!dbg.contains("fake-gemini-value"));
        assert!(!dbg.contains("fake-compat-value"));
        assert!(dbg.contains("http://127.0.0.1:11434/v1"));
    }
}
