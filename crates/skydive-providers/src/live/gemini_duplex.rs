use super::{protocol::Events, Capabilities};
use serde_json::{json, Value};

pub fn setup(caps: Capabilities) -> Value {
    json!({"event_type":"interaction.create","model":"gemini-live-duplex-1","store":false,
 "system_instruction":caps.policy(),"generation_config":{"thinking_level":"low","audio_config":{"input_stream":"audio/pcm;rate=16000"}},"tools":caps.declarations(false)})
}
pub fn setup_v1(caps: Capabilities) -> Value {
    json!({"event_type":"interaction.create","model":"gemini-live-1","store":false,
 "system_instruction":caps.policy(),"generation_config":{"thinking_level":"minimal","audio_config":{"input_stream":"audio/pcm;rate=16000"}},"tools":caps.declarations(false)})
}
pub fn encode(c: &Value) -> Vec<Value> {
    let msg = match c["op"].as_str() {
        Some("live_audio") => json!({"event_type":"input.audio.append","data":c["data"]}),
        Some("live_frame") => {
            json!({"event_type":"input.video.append","mime_type":"image/jpeg","data":c["data"]})
        }
        Some("live_tool_result") => {
            json!({"event_type":"function_result","call_id":c["call_id"],"name":c["name"],"is_error":c["result"]["accepted"]==false,"result":c["result"]})
        }
        _ => return vec![],
    };
    vec![msg]
}
pub fn encode_v1(c: &Value) -> Vec<Value> {
    let msg = match c["op"].as_str() {
        Some("live_audio") => json!({"event_type":"input.audio.append","data":c["data"]}),
        Some("live_frame") => {
            json!({"event_type":"input.video.append","mime_type":"image/jpeg","data":c["data"]})
        }
        Some("live_text") => {
            json!({"event_type":"input","content":[{"type":"text","text":c["text"]}],"mode":"immediate"})
        }
        Some("live_event") => {
            json!({"event_type":"input","content":[{"type":"text","text":c["text"]}],"mode":"queue"})
        }
        Some("live_tool_result") => {
            json!({"event_type":"function_result","call_id":c["call_id"],"name":c["name"],"is_error":c["result"]["accepted"]==false,"result":c["result"]})
        }
        _ => return vec![],
    };
    vec![msg]
}
pub fn ingest(e: &mut Events, v: &Value) {
    match v["event_type"].as_str(){
 Some("output.audio.append")=>e.audio(&v["data"]),
 Some("output.transcript.start"|"output.transcript.delta"|"output.transcript.stop")=>e.push(json!({"type":"transcript","role":if v["source"]=="user"{"user"}else{"assistant"},"phase":v["event_type"],"text":v["delta"].as_str().or(v["text"].as_str()).unwrap_or_default()})),
 Some("function_call")=>e.call(&v["call_id"],&v["name"],&v["arguments"]),
 Some("interaction.requires_reconnection")=>e.push(json!({"type":"reconnecting"})),
 Some("interaction.complete"|"interaction.completed"|"interaction.cancelled")=>e.push(json!({"type":"closed"})),
 Some("output.interrupted")=>e.push(json!({"type":"interrupted"})),
 _=>()
 }
}
