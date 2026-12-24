use crate::TransportError;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use skydive_protocol::{
    DEFAULT_CLIENT_VERSION, INITIAL_BWE_BPS, SKYDIVE_WEBRTC_FIELD_TRIALS,
    WIREGUARD_SAFE_RTP_PAYLOAD_MAX,
};
use std::collections::BTreeMap;
use std::time::Duration;
use url::Url;

pub const DEFAULT_ENDPOINT_URL: &str = "https://chatgpt.com/realtime/sd";
pub const DEFAULT_ICE_GATHER_POLL_MS: u64 = 20;
pub const DEFAULT_DC_ID: u16 = 0;
pub const DEFAULT_DC_ORDERED: bool = true;
pub const DEFAULT_CONSENT_INTERVAL_MS: u64 = 500;
pub const DEFAULT_CONSENT_FAILURES: u32 = 60;
pub const DEFAULT_RTP_HISTORY_SIZE: usize = 1_024;

/// Common Windows/desktop TUN and VPN interface markers observed alongside local proxy clients.
const TUN_INTERFACE_KEYWORDS: &[&str] = &[
    "wintun",
    "utun",
    "tun",
    "tap",
    "wireguard",
    "tailscale",
    "clash",
    "mihomo",
    "sing-box",
    "singbox",
    "flclash",
    "nekobox",
    "v2ray",
    "xray",
    "shadowrocket",
    "warp",
    "cloudflarewarp",
    "zerotier",
    "openvpn",
    "wg0",
];

/// Transport settings matching OpenAI Skydive's WebRTC and signaling configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportSettings {
    pub endpoint_url: String,
    pub client_version: String,
    pub field_trials: String,
    pub initial_bwe_bps: u64,
    pub rtp_max_payload: usize,
    pub ice_gather_poll_ms: u64,
    pub dc_id: u16,
    pub dc_ordered: bool,
    pub consent_interval_ms: u64,
    pub consent_failures: u32,
    pub rtp_history_size: usize,
    pub encoder_warmup_enabled: bool,
}

impl Default for TransportSettings {
    fn default() -> Self {
        Self {
            endpoint_url: DEFAULT_ENDPOINT_URL.to_string(),
            client_version: DEFAULT_CLIENT_VERSION.to_string(),
            field_trials: SKYDIVE_WEBRTC_FIELD_TRIALS.to_string(),
            initial_bwe_bps: INITIAL_BWE_BPS,
            rtp_max_payload: WIREGUARD_SAFE_RTP_PAYLOAD_MAX,
            ice_gather_poll_ms: DEFAULT_ICE_GATHER_POLL_MS,
            dc_id: DEFAULT_DC_ID,
            dc_ordered: DEFAULT_DC_ORDERED,
            consent_interval_ms: DEFAULT_CONSENT_INTERVAL_MS,
            consent_failures: DEFAULT_CONSENT_FAILURES,
            rtp_history_size: DEFAULT_RTP_HISTORY_SIZE,
            encoder_warmup_enabled: true,
        }
    }
}

impl TransportSettings {
    pub fn with_endpoint(endpoint_url: impl Into<String>) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            ..Self::default()
        }
    }

    pub fn parsed_field_trials(&self) -> Result<FieldTrials, TransportError> {
        parse_field_trials(&self.field_trials)
    }

    /// Extracts the origin (`scheme://host[:port]`) from `endpoint_url`.
    pub fn origin(&self) -> Result<String, TransportError> {
        let parsed = Url::parse(&self.endpoint_url)
            .map_err(|err| TransportError::InvalidUrl(format!("{}: {err}", self.endpoint_url)))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| TransportError::InvalidUrl("endpoint URL missing host".into()))?;
        let mut origin = format!("{}://{}", parsed.scheme(), host);
        if let Some(port) = parsed.port() {
            origin.push(':');
            origin.push_str(&port.to_string());
        }
        Ok(origin)
    }
}

/// Proxy routing mode for HTTP signaling and UDP WebRTC media/SCTP traffic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ProxyMode {
    Direct,
    #[default]
    System,
    Http(String),
    Socks5(String),
    TunnelSplit {
        http_proxy: String,
        udp_socks5: String,
    },
}

/// Proxy and TUN diagnostic configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ProxyConfig {
    #[serde(default)]
    pub mode: ProxyMode,
    #[serde(default)]
    pub no_proxy: Vec<String>,
    #[serde(default)]
    pub tun_interface_hint: Option<String>,
    #[serde(default)]
    pub system_http_proxy: Option<String>,
    #[serde(default)]
    pub system_https_proxy: Option<String>,
    #[serde(default)]
    pub system_all_proxy: Option<String>,
    #[serde(default)]
    pub detected_interfaces: Vec<String>,
}

impl ProxyConfig {
    pub fn direct() -> Self {
        Self {
            mode: ProxyMode::Direct,
            ..Self::default()
        }
    }

    pub fn system() -> Self {
        Self {
            mode: ProxyMode::System,
            ..Self::default()
        }
    }

    pub fn http(url: impl Into<String>) -> Self {
        Self {
            mode: ProxyMode::Http(url.into()),
            ..Self::default()
        }
    }

    pub fn socks5(url: impl Into<String>) -> Self {
        Self {
            mode: ProxyMode::Socks5(url.into()),
            ..Self::default()
        }
    }

    pub fn tunnel_split(http_proxy: impl Into<String>, udp_socks5: impl Into<String>) -> Self {
        Self {
            mode: ProxyMode::TunnelSplit {
                http_proxy: http_proxy.into(),
                udp_socks5: udp_socks5.into(),
            },
            ..Self::default()
        }
    }

    pub fn conflict_report(&self) -> ProxyConflictReport {
        detect_windows_proxy_tun_conflict(self)
    }
}

/// Actionable diagnostic output for Windows system-proxy + TUN conflicts
/// (see `openai/codex#69596` and `#70280`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyConflictReport {
    pub has_conflict: bool,
    pub warnings: Vec<String>,
    pub recommended_mode: Option<ProxyMode>,
    pub detected_tun_interfaces: Vec<String>,
    pub detected_system_proxies: Vec<String>,
}

/// Inspects `ProxyConfig` plus current process proxy environment variables to surface
/// explicit Windows system-proxy + TUN conflicts instead of opaque connection failures.
pub fn detect_windows_proxy_tun_conflict(config: &ProxyConfig) -> ProxyConflictReport {
    let mut env_proxies = BTreeMap::new();
    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        if let Ok(value) = std::env::var(key) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                env_proxies.insert(key.to_ascii_uppercase(), trimmed.to_string());
            }
        }
    }

    let mut ifaces = config.detected_interfaces.clone();
    if let Some(hint) = &config.tun_interface_hint {
        let trimmed = hint.trim();
        if !trimmed.is_empty() {
            ifaces.push(trimmed.to_string());
        }
    }

    detect_proxy_tun_conflict_from_env_and_ifaces(config, &env_proxies, &ifaces)
}

/// Pure conflict detector accepting explicit environment proxy values and interface names
/// so diagnostics can be tested deterministically without mutating process env vars.
pub fn detect_proxy_tun_conflict_from_env_and_ifaces(
    config: &ProxyConfig,
    env_proxies: &BTreeMap<String, String>,
    interfaces: &[String],
) -> ProxyConflictReport {
    let mut detected_system_proxies = Vec::new();
    let push_unique = |list: &mut Vec<String>, value: String| {
        if !value.is_empty() && !list.iter().any(|existing| existing.eq_ignore_ascii_case(&value)) {
            list.push(value);
        }
    };

    for field in [
        &config.system_http_proxy,
        &config.system_https_proxy,
        &config.system_all_proxy,
    ]
    .into_iter()
    .flatten()
    {
        push_unique(&mut detected_system_proxies, field.trim().to_string());
    }
    for value in env_proxies.values() {
        push_unique(&mut detected_system_proxies, value.trim().to_string());
    }

    let mut detected_tun_interfaces = Vec::new();
    for iface in interfaces {
        let trimmed = iface.trim();
        if is_tun_interface_name(trimmed)
            && !detected_tun_interfaces
                .iter()
                .any(|existing: &String| existing.eq_ignore_ascii_case(trimmed))
        {
            detected_tun_interfaces.push(trimmed.to_string());
        }
    }

    let has_tun = !detected_tun_interfaces.is_empty();
    let has_system_proxy = !detected_system_proxies.is_empty();
    let has_loopback_proxy = detected_system_proxies.iter().any(|p| is_loopback_proxy(p));

    let mut warnings = Vec::new();
    let mut recommended_mode = None;
    let mut has_conflict = false;

    match &config.mode {
        ProxyMode::System => {
            if has_tun && has_system_proxy {
                has_conflict = true;
                let proxy_list = detected_system_proxies.join(", ");
                let tun_list = detected_tun_interfaces.join(", ");
                warnings.push(format!(
                    "Windows system proxy ({proxy_list}) and active TUN/VPN adapter ({tun_list}) \
                     are both enabled. HTTPS signaling (/realtime/sd) routes through the HTTP \
                     proxy while WebRTC UDP/ICE/DTLS bypasses it over the TUN adapter, causing \
                     asymmetric exit IPs and SDP/STUN rejection (see openai/codex#69596, #70280)."
                ));
                if has_loopback_proxy {
                    warnings.push(
                        "Loopback proxy detected alongside TUN mode (e.g. Clash/mihomo/v2ray). \
                         Disable the system proxy to use pure TUN (ProxyMode::Direct) or switch to \
                         ProxyMode::TunnelSplit { http_proxy, udp_socks5 }."
                            .to_string(),
                    );
                }
                recommended_mode = Some(ProxyMode::Direct);
            } else if has_system_proxy
                && detected_system_proxies
                    .iter()
                    .all(|p| p.to_ascii_lowercase().starts_with("http"))
            {
                warnings.push(
                    "HTTP-only system proxy detected: TCP signaling will use the proxy, but \
                     WebRTC UDP/DTLS media may bypass it. If connections stall, configure \
                     ProxyMode::TunnelSplit or enable a TUN interface."
                        .to_string(),
                );
            }
        }
        ProxyMode::Http(http_url) => {
            if let Err(err) = validate_proxy_url(http_url, &["http", "https"], "http") {
                has_conflict = true;
                warnings.push(err.to_string());
            } else if has_tun {
                has_conflict = true;
                let tun_list = detected_tun_interfaces.join(", ");
                warnings.push(format!(
                    "Explicit HTTP proxy ({http_url}) conflicts with active TUN/VPN adapter \
                     ({tun_list}): signaling uses HTTP proxy while WebRTC UDP/ICE traverses the \
                     TUN interface, which can trigger STUN/ICE failures. Use ProxyMode::Direct \
                     (pure TUN) or ProxyMode::TunnelSplit."
                ));
                recommended_mode = Some(ProxyMode::Direct);
            }
        }
        ProxyMode::Socks5(socks_url) => {
            if let Err(err) = validate_proxy_url(socks_url, &["socks5", "socks5h"], "socks5") {
                has_conflict = true;
                warnings.push(err.to_string());
            } else if has_tun && is_loopback_proxy(socks_url) {
                warnings.push(format!(
                    "Loopback SOCKS5 proxy ({socks_url}) configured while TUN adapter ({}) is \
                     active; verify DNS/UDP routing does not double-tunnel.",
                    detected_tun_interfaces.join(", ")
                ));
            }
        }
        ProxyMode::Direct => {
            if has_system_proxy {
                warnings.push(format!(
                    "ProxyMode::Direct bypasses detected system proxy settings ({}).",
                    detected_system_proxies.join(", ")
                ));
            }
            if has_tun {
                warnings.push(format!(
                    "Pure TUN routing detected ({}): keep rtp_max_payload <= {} bytes to avoid \
                     WireGuard/TUN packet fragmentation.",
                    detected_tun_interfaces.join(", "),
                    WIREGUARD_SAFE_RTP_PAYLOAD_MAX
                ));
            }
        }
        ProxyMode::TunnelSplit {
            http_proxy,
            udp_socks5,
        } => {
            if let Err(err) = validate_proxy_url(http_proxy, &["http", "https"], "http_proxy") {
                has_conflict = true;
                warnings.push(err.to_string());
            }
            if let Err(err) = validate_proxy_url(udp_socks5, &["socks5", "socks5h"], "udp_socks5") {
                has_conflict = true;
                warnings.push(err.to_string());
            }
        }
    }

    ProxyConflictReport {
        has_conflict,
        warnings,
        recommended_mode,
        detected_tun_interfaces,
        detected_system_proxies,
    }
}

fn is_tun_interface_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    TUN_INTERFACE_KEYWORDS
        .iter()
        .any(|kw| lower.contains(kw))
}

fn is_loopback_proxy(raw_url: &str) -> bool {
    if let Ok(parsed) = Url::parse(raw_url) {
        if let Some(host) = parsed.host_str() {
            let h = host.trim_matches(['[', ']']);
            return h.eq_ignore_ascii_case("localhost") || h == "127.0.0.1" || h == "::1";
        }
    }
    let lower = raw_url.to_ascii_lowercase();
    lower.contains("127.0.0.1") || lower.contains("localhost") || lower.contains("[::1]")
}

fn validate_proxy_url(
    raw: &str,
    allowed_schemes: &[&str],
    label: &str,
) -> Result<Url, TransportError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(TransportError::ProxyConfig(format!(
            "{label} proxy URL must not be empty"
        )));
    }
    let parsed = Url::parse(trimmed).map_err(|err| {
        TransportError::ProxyConfig(format!("invalid {label} proxy URL '{trimmed}': {err}"))
    })?;
    if !allowed_schemes
        .iter()
        .any(|scheme| parsed.scheme().eq_ignore_ascii_case(scheme))
    {
        return Err(TransportError::ProxyConfig(format!(
            "{label} proxy URL '{trimmed}' must use scheme in {:?}",
            allowed_schemes
        )));
    }
    if parsed.host_str().is_none() {
        return Err(TransportError::ProxyConfig(format!(
            "{label} proxy URL '{trimmed}' is missing a host"
        )));
    }
    Ok(parsed)
}

/// Builds a `reqwest::Client` configured according to `ProxyConfig`.
pub fn build_http_client(proxy: &ProxyConfig, timeout: Duration) -> Result<Client, TransportError> {
    if timeout.is_zero() {
        return Err(TransportError::ProxyConfig(
            "HTTP client timeout must be greater than zero".into(),
        ));
    }

    let mut builder = Client::builder().timeout(timeout);
    let no_proxy_joined = proxy
        .no_proxy
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(",");
    let no_proxy = if no_proxy_joined.is_empty() {
        None
    } else {
        reqwest::NoProxy::from_string(&no_proxy_joined)
    };

    match &proxy.mode {
        ProxyMode::Direct => {
            builder = builder.no_proxy();
        }
        ProxyMode::System => {
            // Reqwest respects system/env proxy settings by default.
        }
        ProxyMode::Http(url) => {
            validate_proxy_url(url, &["http", "https"], "http")?;
            let mut req_proxy = reqwest::Proxy::all(url)
                .map_err(|err| TransportError::ProxyConfig(format!("invalid HTTP proxy: {err}")))?;
            if let Some(np) = no_proxy {
                req_proxy = req_proxy.no_proxy(Some(np));
            }
            builder = builder.no_proxy().proxy(req_proxy);
        }
        ProxyMode::Socks5(url) => {
            validate_proxy_url(url, &["socks5", "socks5h"], "socks5")?;
            let mut req_proxy = reqwest::Proxy::all(url).map_err(|err| {
                TransportError::ProxyConfig(format!(
                    "SOCKS5 proxy '{url}' cannot be used for reqwest HTTP signaling ({err}); \
                     use ProxyMode::Http or ProxyMode::TunnelSplit with an HTTP/HTTPS signaling proxy"
                ))
            })?;
            if let Some(np) = no_proxy {
                req_proxy = req_proxy.no_proxy(Some(np));
            }
            builder = builder.no_proxy().proxy(req_proxy);
        }
        ProxyMode::TunnelSplit {
            http_proxy,
            udp_socks5,
        } => {
            validate_proxy_url(http_proxy, &["http", "https"], "http_proxy")?;
            validate_proxy_url(udp_socks5, &["socks5", "socks5h"], "udp_socks5")?;
            let mut req_proxy = reqwest::Proxy::all(http_proxy).map_err(|err| {
                TransportError::ProxyConfig(format!("invalid split HTTP proxy: {err}"))
            })?;
            if let Some(np) = no_proxy {
                req_proxy = req_proxy.no_proxy(Some(np));
            }
            builder = builder.no_proxy().proxy(req_proxy);
        }
    }

    builder.build().map_err(TransportError::from)
}

/// Structured parameters for `WebRTC-ProbingScreenshareBwe` (libwebrtc ALR experiment format).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenshareBweConfig {
    pub pacing_factor: f64,
    pub max_paced_queue_time_ms: u32,
    pub alr_bandwidth_usage_percent: u32,
    pub alr_start_budget_level_percent: i32,
    pub alr_stop_budget_level_percent: i32,
    pub group_id: u32,
    pub raw: String,
}

/// Structured representation of all 6 Skydive Chromium WebRTC Field Trials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldTrials {
    pub force_dtls_13: bool,
    pub sctp_snap: bool,
    pub ice_handshake_dtls: bool,
    pub probing_screenshare_bwe: Option<ScreenshareBweConfig>,
    pub pacer_pad_in_silence: bool,
    pub bwe_min_packet_size_zero: bool,
    pub raw_entries: BTreeMap<String, String>,
}

/// Parses a Chromium WebRTC field trials string (`Key/Value/Key2/Value2/...`) into
/// structured Skydive flags.
pub fn parse_field_trials(spec: &str) -> Result<FieldTrials, TransportError> {
    let trimmed = spec.trim();
    let mut raw_entries = BTreeMap::new();

    if !trimmed.is_empty() {
        let stripped = trimmed.strip_suffix('/').unwrap_or(trimmed);
        let tokens: Vec<&str> = stripped.split('/').collect();
        if tokens.len() % 2 != 0 {
            return Err(TransportError::InvalidFieldTrials(format!(
                "expected key/value pairs separated by '/', got {} tokens in '{spec}'",
                tokens.len()
            )));
        }
        for pair in tokens.chunks_exact(2) {
            let key = pair[0].trim();
            let value = pair[1].trim();
            if key.is_empty() || value.is_empty() {
                return Err(TransportError::InvalidFieldTrials(format!(
                    "empty field trial key or value in '{spec}'"
                )));
            }
            raw_entries.insert(key.to_string(), value.to_string());
        }
    }

    let is_enabled = |key: &str| {
        raw_entries
            .get(key)
            .map(|v| v.eq_ignore_ascii_case("Enabled"))
            .unwrap_or(false)
    };

    let probing_screenshare_bwe = match raw_entries.get("WebRTC-ProbingScreenshareBwe") {
        Some(value) if value.eq_ignore_ascii_case("Disabled") => None,
        Some(value) => Some(parse_screenshare_bwe(value)?),
        None => None,
    };

    let bwe_min_packet_size_zero = raw_entries
        .get("WebRTC-Bwe-ProbingBehavior")
        .map(|value| {
            value.split(',').any(|kv| {
                let mut parts = kv.splitn(2, ':');
                match (parts.next(), parts.next()) {
                    (Some(k), Some(v)) => {
                        k.trim() == "min_packet_size" && v.trim().parse::<u64>().ok() == Some(0)
                    }
                    _ => false,
                }
            })
        })
        .unwrap_or(false);

    Ok(FieldTrials {
        force_dtls_13: is_enabled("WebRTC-ForceDtls13"),
        sctp_snap: is_enabled("WebRTC-Sctp-Snap"),
        ice_handshake_dtls: is_enabled("WebRTC-IceHandshakeDtls"),
        probing_screenshare_bwe,
        pacer_pad_in_silence: is_enabled("WebRTC-Pacer-PadInSilence"),
        bwe_min_packet_size_zero,
        raw_entries,
    })
}

fn parse_screenshare_bwe(value: &str) -> Result<ScreenshareBweConfig, TransportError> {
    let parts: Vec<&str> = value.split(',').map(|p| p.trim()).collect();
    if parts.len() != 6 {
        return Err(TransportError::InvalidFieldTrials(format!(
            "WebRTC-ProbingScreenshareBwe expects 6 comma-separated parameters, got '{}'",
            value
        )));
    }
    let pacing_factor = parts[0].parse::<f64>().map_err(|err| {
        TransportError::InvalidFieldTrials(format!("invalid pacing_factor '{}': {err}", parts[0]))
    })?;
    let max_paced_queue_time_ms = parts[1].parse::<u32>().map_err(|err| {
        TransportError::InvalidFieldTrials(format!(
            "invalid max_paced_queue_time_ms '{}': {err}",
            parts[1]
        ))
    })?;
    let alr_bandwidth_usage_percent = parts[2].parse::<u32>().map_err(|err| {
        TransportError::InvalidFieldTrials(format!(
            "invalid alr_bandwidth_usage_percent '{}': {err}",
            parts[2]
        ))
    })?;
    let alr_start_budget_level_percent = parts[3].parse::<i32>().map_err(|err| {
        TransportError::InvalidFieldTrials(format!(
            "invalid alr_start_budget_level_percent '{}': {err}",
            parts[3]
        ))
    })?;
    let alr_stop_budget_level_percent = parts[4].parse::<i32>().map_err(|err| {
        TransportError::InvalidFieldTrials(format!(
            "invalid alr_stop_budget_level_percent '{}': {err}",
            parts[4]
        ))
    })?;
    let group_id = parts[5].parse::<u32>().map_err(|err| {
        TransportError::InvalidFieldTrials(format!("invalid group_id '{}': {err}", parts[5]))
    })?;

    Ok(ScreenshareBweConfig {
        pacing_factor,
        max_paced_queue_time_ms,
        alr_bandwidth_usage_percent,
        alr_start_budget_level_percent,
        alr_stop_budget_level_percent,
        group_id,
        raw: value.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_six_skydive_field_trials() {
        let parsed = parse_field_trials(SKYDIVE_WEBRTC_FIELD_TRIALS).unwrap();
        assert!(parsed.force_dtls_13);
        assert!(parsed.sctp_snap);
        assert!(parsed.ice_handshake_dtls);
        assert!(parsed.pacer_pad_in_silence);
        assert!(parsed.bwe_min_packet_size_zero);

        let bwe = parsed.probing_screenshare_bwe.expect("bwe trial missing");
        assert!((bwe.pacing_factor - 2.0).abs() < f64::EPSILON);
        assert_eq!(bwe.max_paced_queue_time_ms, 2875);
        assert_eq!(bwe.alr_bandwidth_usage_percent, 80);
        assert_eq!(bwe.alr_start_budget_level_percent, 40);
        assert_eq!(bwe.alr_stop_budget_level_percent, -60);
        assert_eq!(bwe.group_id, 3);
        assert_eq!(parsed.raw_entries.len(), 6);
    }

    #[test]
    fn rejects_malformed_field_trials() {
        let err = parse_field_trials("WebRTC-ForceDtls13/Enabled/DanglingKey/").unwrap_err();
        assert!(matches!(err, TransportError::InvalidFieldTrials(_)));

        let err = parse_field_trials("WebRTC-ProbingScreenshareBwe/2.0,100/").unwrap_err();
        assert!(matches!(err, TransportError::InvalidFieldTrials(_)));
    }

    #[test]
    fn detects_windows_system_proxy_and_tun_conflict() {
        let cfg = ProxyConfig::system();
        let mut env = BTreeMap::new();
        env.insert("HTTPS_PROXY".to_string(), "http://127.0.0.1:7890".to_string());
        let ifaces = vec!["Ethernet".to_string(), "Mihomo Wintun".to_string()];

        let report = detect_proxy_tun_conflict_from_env_and_ifaces(&cfg, &env, &ifaces);
        assert!(report.has_conflict);
        assert_eq!(report.recommended_mode, Some(ProxyMode::Direct));
        assert_eq!(report.detected_tun_interfaces, vec!["Mihomo Wintun"]);
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("69596") && w.contains("70280")));
        assert!(report.warnings.iter().any(|w| w.contains("Loopback proxy")));
    }

    #[test]
    fn detects_explicit_http_proxy_vs_tun_conflict() {
        let cfg = ProxyConfig::http("http://127.0.0.1:7897");
        let report = detect_proxy_tun_conflict_from_env_and_ifaces(
            &cfg,
            &BTreeMap::new(),
            &["Tailscale".to_string()],
        );
        assert!(report.has_conflict);
        assert_eq!(report.recommended_mode, Some(ProxyMode::Direct));
    }

    #[test]
    fn tunnel_split_avoids_conflict_warning_when_valid() {
        let cfg = ProxyConfig::tunnel_split("http://127.0.0.1:7890", "socks5://127.0.0.1:7891");
        let report = detect_proxy_tun_conflict_from_env_and_ifaces(
            &cfg,
            &BTreeMap::new(),
            &["wintun0".to_string()],
        );
        assert!(!report.has_conflict);
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn default_transport_settings_match_skydive_spec() {
        let s = TransportSettings::default();
        assert_eq!(s.endpoint_url, "https://chatgpt.com/realtime/sd");
        assert_eq!(s.initial_bwe_bps, 2_000_000);
        assert_eq!(s.rtp_max_payload, 1_050);
        assert_eq!(s.ice_gather_poll_ms, 20);
        assert_eq!(s.dc_id, 0);
        assert!(s.dc_ordered);
        assert_eq!(s.consent_interval_ms, 500);
        assert_eq!(s.consent_failures, 60);
        assert_eq!(s.rtp_history_size, 1_024);
        assert!(s.encoder_warmup_enabled);
        assert_eq!(s.origin().unwrap(), "https://chatgpt.com");
    }

    #[test]
    fn build_http_client_supports_direct_and_http_and_tunnel_split() {
        let timeout = Duration::from_secs(5);
        assert!(build_http_client(&ProxyConfig::direct(), timeout).is_ok());
        assert!(build_http_client(&ProxyConfig::http("http://127.0.0.1:7890"), timeout).is_ok());
        assert!(build_http_client(
            &ProxyConfig::tunnel_split("http://127.0.0.1:7890", "socks5://127.0.0.1:7891"),
            timeout
        )
        .is_ok());
        assert!(build_http_client(&ProxyConfig::http("ftp://bad"), timeout).is_err());
    }
}
