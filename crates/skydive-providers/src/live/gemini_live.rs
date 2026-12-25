use super::{
    capabilities::{declarations, POLICY},
    protocol::Events,
};
use serde_json::{json, Value};

pub fn setup(resume: Option<&str>) -> Value {
    let mut v = json!({"setup":{
    "model":"models/gemini-4-live",
    "generationConfig":{"responseModalities":["AUDIO"]},
    "inputAudioTranscription":{},"outputAudioTranscription":{},
    "systemInstruction":{"parts":[{"text":POLICY}]},
    "tools":[{"functionDeclarations":declarations(true)}],
    "contextWindowCompression":{"slidingWindow":{}},"sessionResumption":{}
    }});
    if let Some(handle) = resume {
        v["setup"]["sessionResumption"]["handle"] = json!(handle)
    }
    v
}
pub fn encode(c: &Value) -> Vec<Value> {
    let msg = match c["op"].as_str() {
        Some("live_audio") => {
            json!({"realtimeInput":{"audio":{"mimeType":"audio/pcm;rate=16000","data":c["data"]}}})
        }
        Some("live_frame") => {
            json!({"realtimeInput":{"video":{"mimeType":"image/jpeg","data":c["data"]}}})
        }
        Some("live_text" | "live_event") => json!({"realtimeInput":{"text":c["text"]}}),
        Some("live_tool_result") => {
            json!({"toolResponse":{"functionResponses":[{"id":c["call_id"],"name":c["name"],"response":c["result"],"scheduling":"WHEN_IDLE"}]}})
        }
        _ => return vec![],
    };
    vec![msg]
}
pub fn ingest(e: &mut Events, v: &Value, resume: &mut Option<String>) {
    let update = &v["sessionResumptionUpdate"];
    if update["resumable"] == true {
        *resume = update["newHandle"].as_str().map(str::to_owned)
    }
    if !v["goAway"].is_null() {
        e.push(json!({"type":"reconnecting"}));
        return;
    }
    for id in v["toolCallCancellation"]["ids"]
        .as_array()
        .into_iter()
        .flatten()
    {
        if let Some(s) = id.as_str() {
            if e.seen.len() < 4096 {
                e.seen.insert(s.to_owned());
            }
            e.push(json!({"type":"tool_cancelled","call_id":id}))
        }
    }
    let s = &v["serverContent"];
    if s["interrupted"] == true {
        e.push(json!({"type":"interrupted"}));
        return;
    }
    for part in s["modelTurn"]["parts"].as_array().into_iter().flatten() {
        if part["thought"] != true {
            e.audio(&part["inlineData"]["data"]);
            e.transcript("assistant", &part["text"]);
        }
    }
    e.transcript("user", &s["inputTranscription"]["text"]);
    e.transcript("assistant", &s["outputTranscription"]["text"]);
    for f in v["toolCall"]["functionCalls"]
        .as_array()
        .into_iter()
        .flatten()
    {
        e.call(&f["id"], &f["name"], &f["args"])
    }
}
