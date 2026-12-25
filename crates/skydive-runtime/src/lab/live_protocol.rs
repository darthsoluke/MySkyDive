use serde_json::{json, Value};
use skydive_providers::live::Capabilities;
pub const MODELS: [&str; 4] = [
    "gemini-live-1",
    "gemini-live-duplex-1",
    "gemini-4-live",
    "gpt-realtime-2.1",
];
pub const STAMP: [&str; 6] = [
    "live_id",
    "generation",
    "epoch",
    "action_id",
    "revision",
    "context_version",
];

pub(super) fn sensitive(v: &Value) -> bool {
    match v {
        Value::Object(m) => m.iter().any(|(k, v)| {
            matches!(
                k.to_lowercase().as_str(),
                "api_key"
                    | "apikey"
                    | "token"
                    | "authorization"
                    | "url"
                    | "proxy"
                    | "proxy_url"
                    | "access_token"
            ) || sensitive(v)
        }),
        Value::Array(a) => a.iter().any(sensitive),
        Value::String(s) => ["https://", "http://", "wss://", "ws://", "bearer ", "sk-"]
            .iter()
            .any(|p| s.to_ascii_lowercase().contains(p)),
        _ => false,
    }
}
pub fn capabilities(v: &Value) -> Capabilities {
    Capabilities {
        physical_ops: v["capabilities"]
            .as_array()
            .is_some_and(|xs| xs.iter().any(|x| x == "physical_ops")),
        bimanual: v["capabilities"]
            .as_array()
            .is_some_and(|xs| xs.iter().any(|x| x == "bimanual")),
        duplex_control: v["capabilities"]
            .as_array()
            .is_some_and(|xs| xs.iter().any(|x| x == "duplex_control")),
    }
}

pub fn parse(line: &str) -> Option<Value> {
    if line.len() > 1_500_000 {
        return None;
    }
    let v: Value = serde_json::from_str(line).ok()?;
    if v.get("v").is_some_and(|n| n != 1)
        || v.as_object()?.keys().any(|k| {
            !STAMP.contains(&k.as_str())
                && !matches!(
                    k.as_str(),
                    "v" | "op"
                        | "model"
                        | "capabilities"
                        | "audio_mode"
                        | "data"
                        | "text"
                        | "scope"
                        | "call_id"
                        | "name"
                        | "result"
                        | "camera_id"
                        | "frame_seq"
                        | "capture_ns"
                        | "calibration_id"
                        | "played_ms"
                )
        })
    {
        return None;
    }
    if let Some(list) = v.get("capabilities") {
        if !matches!(v["op"].as_str(), Some("live_providers" | "live_open"))
            || !list
                .as_array()?
                .iter()
                .all(|x| x == "bimanual" || x == "physical_ops" || x == "duplex_control")
        {
            return None;
        }
    }
    for k in &STAMP[1..] {
        if v.get(k).is_some_and(|x| x.as_u64().is_none()) {
            return None;
        }
    }
    if v.as_object()?
        .iter()
        .any(|(k, x)| k != "data" && sensitive(x))
    {
        return None;
    }
    if v.get("data").is_some() && !matches!(v["op"].as_str(), Some("live_frame" | "live_audio")) {
        return None;
    }
    if v["op"] == "live_event" && !STAMP.iter().all(|k| v.get(k).is_some()) {
        return None;
    }
    if v["op"] == "live_open" && v.get("generation").is_some_and(|g| g != 1) {
        return None;
    }
    let valid = match v["op"].as_str()? {
        "live_open" => {
            MODELS.contains(&v["model"].as_str()?)
                && matches!(
                    v["audio_mode"].as_str().unwrap_or("off"),
                    "off" | "pipe" | "device" | "auto"
                )
                && v["live_id"]
                    .as_str()
                    .is_some_and(|x| !x.is_empty() && x.len() < 100)
        }
        "live_providers" | "live_close" | "live_event" => true,
        "live_interrupt" => matches!(
            v["scope"].as_str()?,
            "speech" | "response" | "action" | "task" | "stop"
        ),
        "live_frame" => v["data"].is_string() && v.get("camera_id").is_none_or(|id| id == "head"),
        "live_audio" => v["data"].is_string(),
        "live_text" => v["text"].is_string(),
        "live_tool_result" => v["call_id"].is_string() && v["result"].is_object(),
        _ => false,
    };
    valid.then_some(v)
}
pub fn stamp(v: &Value) -> Value {
    let mut s = json!({"v":1,"live_id":v["live_id"],"generation":1,"epoch":0,"action_id":0,"revision":0,"context_version":0});
    for k in &STAMP[2..] {
        if let Some(n) = v.get(k) {
            s[k] = n.clone()
        }
    }
    s
}
pub fn tagged(mut v: Value, s: &Value) -> Value {
    for k in STAMP {
        v[k] = s[k].clone()
    }
    v["v"] = json!(1);
    v
}
pub fn matches(v: &Value, s: &Value) -> bool {
    STAMP.iter().all(|k| v[*k] == s[*k])
}
