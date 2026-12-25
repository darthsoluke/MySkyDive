use super::live_protocol;
use serde_json::{json, Value};
use skydive_providers::live::Capabilities;
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub struct Registry {
    caps: Capabilities,
    seen: HashSet<String>,
    pending: HashMap<String, String>,
}
impl Registry {
    pub fn new(caps: Capabilities) -> Self {
        Self {
            caps,
            ..Self::default()
        }
    }
    pub fn start(&mut self, ev: &mut Value, s: &Value) -> Option<Value> {
        let id = ev["call_id"].as_str()?.to_owned();
        let name = ev["name"].as_str()?.to_owned();
        if !self.caps.permits(&name, &ev["arguments"])
            || self.seen.len() >= 4096
            || !self.seen.insert(id.clone())
        {
            return None;
        }
        let args = ev["arguments"].as_object_mut()?;
        let ver = args.remove("context_version");
        let cur_cv = s["context_version"].as_u64();
        let ver_ok = match (ver.as_ref().and_then(Value::as_u64), cur_cv) {
            _ if name == "observe" => true,
            (Some(v_u64), Some(c_u64))
                if self.caps.duplex_control
                    && !matches!(name.as_str(), "request_release" | "handoff") =>
            {
                v_u64 <= c_u64 && c_u64.saturating_sub(v_u64) <= 4
            }
            _ => ver.as_ref() == Some(&s["context_version"]),
        };
        let ok = self.pending.len() < 64 && ver_ok;
        if ok {
            self.pending.insert(id.clone(), name.clone());
        }
        Some(
            json!({"op":"live_tool_result","call_id":id,"name":name,"result":{"accepted":ok,"context_version":s["context_version"],"epoch":s["epoch"],"action_id":s["action_id"],"revision":s["revision"]}}),
        )
    }
    pub fn finish(&mut self, v: &Value, s: &Value) -> bool {
        let stamped = if self.caps.duplex_control {
            v["live_id"] == s["live_id"]
                && v["generation"] == s["generation"]
                && v["epoch"] == s["epoch"]
        } else {
            live_protocol::matches(v, s)
        };
        stamped
            && v["call_id"].as_str().is_some_and(|id| {
                self.pending.get(id).is_some_and(|name| v["name"] == *name)
                    && self.pending.remove(id).is_some()
            })
    }
    pub fn cancel(&mut self, id: &str) {
        self.pending.remove(id);
    }
    pub fn drain(&mut self) -> Vec<Value> {
        self.pending
            .drain()
            .map(|(id, _)| json!({"type":"tool_cancelled","call_id":id}))
            .collect()
    }
}
