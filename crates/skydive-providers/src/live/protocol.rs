use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Model {
    Gemini,
    GeminiV1,
    Duplex,
    OpenAi,
}
impl Model {
    pub fn parse(model: &str) -> Result<Self, String> {
        match model {
            "gemini-4-live" | "models/gemini-4-live" => Ok(Self::Gemini),
            "gemini-live-1" | "models/gemini-live-1" => Ok(Self::GeminiV1),
            "gemini-live-duplex-1" => Ok(Self::Duplex),
            "gpt-realtime-2.1" => Ok(Self::OpenAi),
            _ => Err("unsupported live model".into()),
        }
    }
    pub fn endpoint(self) -> &'static str {
        match self {
            Self::Gemini => "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
            Self::GeminiV1 | Self::Duplex => "wss://generativelanguage.googleapis.com/v1beta/interactions/live",
            Self::OpenAi => "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1",
        }
    }
}
#[derive(Default)]
pub struct Events {
    pub caps: super::Capabilities,
    pub queue: VecDeque<Value>,
    pub seen: HashSet<String>,
    pub continue_after: bool,
    pub item: Option<(String, u64)>,
    pub response: Option<String>,
    pub cancelled: Option<String>,
}
impl Events {
    pub fn push(&mut self, value: Value) {
        if self.queue.len() < 256 {
            self.queue.push_back(value)
        }
    }
    pub fn audio(&mut self, data: &Value) {
        if data.is_string() {
            self.push(json!({"type":"audio_out","data":data,"sample_rate":24000,"encoding":"pcm16","item_id":self.item.as_ref().map(|(id,_)|id)}));
        }
    }
    pub fn transcript(&mut self, role: &str, text: &Value) {
        if text.is_string() {
            self.push(json!({"type":"transcript","role":role,"text":text}))
        }
    }
    pub fn call(&mut self, id: &Value, name: &Value, args: &Value) {
        let (Some(id), Some(name)) = (id.as_str(), name.as_str()) else {
            return;
        };
        if id.is_empty() || id.len() > 256 || self.seen.contains(id) {
            return;
        }
        // Rotate the generation before dropping old IDs, never evict and replay.
        if self.seen.len() >= 4096 {
            self.push(json!({"type":"reconnecting"}));
            return;
        }
        let arguments = if let Some(s) = args.as_str() {
            serde_json::from_str(s).unwrap_or_default()
        } else {
            args.clone()
        };
        if !self.caps.permits(name, &arguments) {
            return;
        }
        self.seen.insert(id.to_owned());
        self.push(json!({"type":"tool_call","call_id":id,"name":name,"context_version":arguments["context_version"],"arguments":arguments}))
    }
}
