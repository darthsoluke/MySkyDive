use crate::commands::DrawingStyleProfile;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Supported platform tokens matching the Skydive wire specification.
/// Note: upstream server rejects `"linux"` and maps Linux clients to `"windows"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Platform {
    Macos,
    Windows,
}

impl Default for Platform {
    fn default() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::Macos
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self::Windows
        }
    }
}

/// 9-level reasoning effort matching Skydive wire schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    XLow,
    Low,
    Medium,
    #[default]
    High,
    XHigh,
    #[serde(rename = "2xhigh")]
    TwoXHigh,
    #[serde(rename = "3xhigh")]
    ThreeXHigh,
    Max,
}

/// 5 semantic channels in streaming model traffic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SemanticChannel {
    Developer,
    User,
    Tool,
    Thinking,
    Message,
}

/// Sleep timing mode controlling whether network/inference latency is credited against sleep duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SleepMode {
    Relative,
    #[default]
    ElapsedCredit,
}

/// Local cursor speed preset (decoupled from cloud model speed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum CursorSpeedPreset {
    Deliberate,
    #[default]
    Balanced,
    Fast,
}

/// Cloud model speed tier (Default vs Pro 500 Fastest).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ModelSpeedTier {
    #[default]
    Default,
    Fastest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimingConfig {
    pub sleep_mode: SleepMode,
    #[serde(default = "default_true")]
    pub client_monotonic: bool,
    #[serde(default = "default_true")]
    pub client_action_freshness: bool,
}

impl Default for TimingConfig {
    fn default() -> Self {
        Self {
            sleep_mode: SleepMode::ElapsedCredit,
            client_monotonic: true,
            client_action_freshness: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyboardConfig {
    #[serde(default = "default_layout")]
    pub layout: String,
    pub keys: Vec<String>,
    #[serde(default)]
    pub symbolic_hotkeys: Vec<String>,
}

impl KeyboardConfig {
    pub fn default_for(platform: Platform) -> Self {
        match platform {
            Platform::Macos => Self {
                layout: "en-US".to_string(),
                keys: vec![
                    "backspace", "cmd", "ctrl", "delete", "down", "end", "enter", "escape", "fn",
                    "home", "left", "option", "pagedown", "pageup", "right", "shift", "space",
                    "tab", "up",
                ]
                .into_iter()
                .map(String::from)
                .collect(),
                symbolic_hotkeys: vec!["spotlight".to_string()],
            },
            Platform::Windows => Self {
                layout: "en-US".to_string(),
                keys: vec![
                    "alt", "backspace", "ctrl", "delete", "down", "end", "enter", "escape", "f1",
                    "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "home",
                    "left", "pagedown", "pageup", "right", "shift", "space", "tab", "up", "win",
                ]
                .into_iter()
                .map(String::from)
                .collect(),
                symbolic_hotkeys: vec![],
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawingConfig {
    #[serde(default)]
    pub style_profile: DrawingStyleProfile,
    pub supported: Vec<String>,
    #[serde(default = "default_palette")]
    pub colors: Vec<String>,
}

impl Default for DrawingConfig {
    fn default() -> Self {
        Self {
            style_profile: DrawingStyleProfile::Original,
            supported: vec![
                "arc",
                "box",
                "canvas",
                "canvas.list",
                "circle",
                "clear",
                "fill",
                "label",
                "line",
                "platter",
                "polyline",
                "rect",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            colors: default_palette(),
        }
    }
}

impl DrawingConfig {
    pub fn ink_profile() -> Self {
        Self {
            style_profile: DrawingStyleProfile::Ink,
            supported: vec!["ink".to_string()],
            colors: default_palette(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputerConfig {
    pub platform: Platform,
    #[serde(default)]
    pub reasoning_effort: ReasoningEffort,
    #[serde(default)]
    pub timing: TimingConfig,
    pub keyboard: KeyboardConfig,
    #[serde(default)]
    pub drawing: DrawingConfig,
    #[serde(default = "default_previews")]
    pub previews: Vec<String>,
    #[serde(default = "default_extensions")]
    pub command_extensions: Vec<String>,
    #[serde(default)]
    pub inspect: bool,
    #[serde(default = "default_capabilities")]
    pub capabilities: Vec<String>,
}

impl Default for ComputerConfig {
    fn default() -> Self {
        let platform = Platform::default();
        Self {
            platform,
            reasoning_effort: ReasoningEffort::High,
            timing: TimingConfig::default(),
            keyboard: KeyboardConfig::default_for(platform),
            drawing: DrawingConfig::default(),
            previews: default_previews(),
            command_extensions: default_extensions(),
            inspect: true,
            capabilities: default_capabilities(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

impl ToolDefinition {
    pub fn function(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self {
            tool_type: "function".to_string(),
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionConfig {
    #[serde(rename = "type")]
    pub session_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dot_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    #[serde(default)]
    pub frame_telemetry: bool,
    pub computer: ComputerConfig,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_revision: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_index: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state_checkpoint: Option<Value>,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            session_type: "skydive".to_string(),
            id: None,
            model: None,
            dot_id: None,
            context: None,
            frame_telemetry: true,
            computer: ComputerConfig::default(),
            tools: Vec::new(),
            state_revision: Some(0),
            window_index: Some(0),
            state_checkpoint: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportOffer {
    #[serde(rename = "type")]
    pub transport_type: String,
    pub dcid: u16,
    pub sdp: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instant_connect: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SignalingOfferRequest {
    pub session: SessionConfig,
    pub transport: TransportOffer,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignalingSessionId {
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportAnswer {
    #[serde(rename = "type")]
    pub transport_type: String,
    pub sdp: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignalingAnswerResponse {
    pub session: SignalingSessionId,
    pub transport: TransportAnswer,
}

fn default_true() -> bool {
    true
}

fn default_layout() -> String {
    "en-US".to_string()
}

fn default_previews() -> Vec<String> {
    vec!["label_text".to_string()]
}

fn default_extensions() -> Vec<String> {
    vec!["confirm".to_string(), "hangup".to_string()]
}

fn default_capabilities() -> Vec<String> {
    vec![
        "pointer".to_string(),
        "keyboard".to_string(),
        "drawing".to_string(),
        "timing".to_string(),
    ]
}

pub fn default_palette() -> Vec<String> {
    vec![
        "black", "blue", "cyan", "gray", "green", "orange", "primary", "purple", "red",
        "secondary", "white", "yellow",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

/// All 34 built-in symbolic hotkeys observed in Skydive.
pub const SYMBOLIC_HOTKEYS: &[&str] = &[
    "spotlight",
    "space_left",
    "space_right",
    "mission_control",
    "app_expose",
    "show_desktop",
    "launchpad",
    "screenshot_full",
    "screenshot_selection",
    "screenshot_window",
    "lock_screen",
    "force_quit",
    "app_switcher",
    "app_switcher_prev",
    "window_cycle",
    "minimize_window",
    "close_window",
    "quit_app",
    "hide_app",
    "fullscreen_toggle",
    "new_tab",
    "close_tab",
    "next_tab",
    "prev_tab",
    "reopen_tab",
    "copy",
    "cut",
    "paste",
    "undo",
    "redo",
    "select_all",
    "find",
    "zoom_in",
    "zoom_out",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbolic_hotkeys_has_34_entries() {
        assert_eq!(SYMBOLIC_HOTKEYS.len(), 34);
    }

    #[test]
    fn session_config_roundtrip() {
        let cfg = SessionConfig::default();
        let json = serde_json::to_string(&cfg).unwrap();
        let decoded: SessionConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, decoded);
        assert_eq!(decoded.session_type, "skydive");
        assert!(decoded.computer.timing.client_action_freshness);
    }

    #[test]
    fn reasoning_effort_serializes_all_9_levels() {
        let levels = [
            (ReasoningEffort::None, "\"none\""),
            (ReasoningEffort::XLow, "\"xlow\""),
            (ReasoningEffort::Low, "\"low\""),
            (ReasoningEffort::Medium, "\"medium\""),
            (ReasoningEffort::High, "\"high\""),
            (ReasoningEffort::XHigh, "\"xhigh\""),
            (ReasoningEffort::TwoXHigh, "\"2xhigh\""),
            (ReasoningEffort::ThreeXHigh, "\"3xhigh\""),
            (ReasoningEffort::Max, "\"max\""),
        ];
        for (level, expected) in levels {
            assert_eq!(serde_json::to_string(&level).unwrap(), expected);
        }
    }
}
