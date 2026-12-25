use super::{
    capabilities::{declarations, POLICY},
    protocol::Events,
};
use serde_json::{json, Value};
pub fn setup() -> Value {
    let pcm = json!({"type":"audio/pcm","rate":24000});
    json!({"type":"session.update","session":{"type":"realtime","instructions":POLICY,"output_modalities":["audio"],"tools":declarations(false),"audio":{"input":{"format":pcm,"turn_detection":{"type":"server_vad","interrupt_response":false,"create_response":true}},"output":{"format":pcm}}}})
}
pub fn encode(e: &mut Events, c: &Value) -> Vec<Value> {
    let mut out = vec![];
    match c["op"].as_str() {
        Some("live_audio") => {
            out.push(json!({"type":"input_audio_buffer.append","audio":c["data"]}))
        }
        Some("live_frame" | "live_text" | "live_event") => {
            let part = if c["op"] == "live_frame" {
                json!({"type":"input_image","image_url":format!("data:image/jpeg;base64,{}",c["data"].as_str().unwrap_or_default())})
            } else {
                json!({"type":"input_text","text":c["text"]})
            };
            out.push(json!({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[part]}}));
            if c["op"] == "live_text" {
                out.push(json!({"type":"response.create"}))
            }
        }
        Some("live_tool_result") => {
            out.push(json!({"type":"conversation.item.create","item":{"type":"function_call_output","call_id":c["call_id"],"output":c["result"].to_string()}}));
            if e.response.is_none() {
                out.push(json!({"type":"response.create"}))
            } else {
                e.continue_after = true
            }
        }
        Some("live_interrupt") => {
            e.continue_after = false;
            if let Some(response) = e.response.take() {
                out.push(json!({"type":"response.cancel","response_id":response}));
                e.cancelled = Some(response);
            }
            if let Some((item, index)) = e.item.take() {
                out.push(json!({"type":"conversation.item.truncate","item_id":item,"content_index":index,"audio_end_ms":c["played_ms"].as_u64().unwrap_or_default()}))
            }
        }
        _ => (),
    }
    out
}
pub fn ingest(e: &mut Events, v: &Value) {
    if e.cancelled.is_some() && e.cancelled.as_deref() == v["response_id"].as_str() {
        return;
    }
    match v["type"].as_str() {
        Some("response.created") => e.response = v["response"]["id"].as_str().map(str::to_owned),
        Some("response.done") => {
            if e.response.as_deref() == v["response"]["id"].as_str() {
                e.response = None;
            }
        }
        Some("input_audio_buffer.speech_started") => e.push(json!({"type":"interrupted"})),
        Some("response.output_audio.delta") => {
            e.item = v["item_id"].as_str().map(|s| {
                (
                    s.to_owned(),
                    v["content_index"].as_u64().unwrap_or_default(),
                )
            });
            e.audio(&v["delta"]);
        }
        Some("response.output_audio_transcript.delta" | "response.output_text.delta") => {
            e.transcript("assistant", &v["delta"])
        }
        Some("conversation.item.input_audio_transcription.completed") => {
            e.transcript("user", &v["transcript"])
        }
        Some("response.function_call_arguments.done") => {
            e.call(&v["call_id"], &v["name"], &v["arguments"])
        }
        Some("response.output_item.done")
            if v["item"]["type"] == "function_call" && v["item"]["status"] == "completed" =>
        {
            let f = &v["item"];
            e.call(&f["call_id"], &f["name"], &f["arguments"])
        }
        _ => (),
    }
}
