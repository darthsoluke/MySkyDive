use serde_json::{json, Value};
pub const TOOLS: [&str; 11] = [
    "observe",
    "gaze",
    "track",
    "reach",
    "amend",
    "slow",
    "hold",
    "cancel_action",
    "request_plan",
    "request_release",
    "report",
];
pub const POLICY:&str="Operate the simulated robot only on user orders. Use observe with context_version 0 to read the current context_version, then echo that exact integer in each call. Refresh it after any motion, rejection or change. Use mm in table coordinates, degrees and speed_scale 0.1..1. gaze controls robot head only. track follows tracking_tray. request_release asks the local support guard. Never assume an accepted command has completed. Use request_plan for complex tasks.";
#[derive(Default, Clone, Copy)]
pub struct Capabilities {
    pub bimanual: bool,
}
impl Capabilities {
    pub fn names(self) -> Vec<&'static str> {
        let mut tools = TOOLS.to_vec();
        if self.bimanual {
            tools.extend(["move", "handoff"])
        }
        tools
    }
    pub fn policy(self) -> String {
        let mut text = POLICY.to_owned();
        if self.bimanual {
            text.push_str(" Use arm left or right to operate one side. Default reach and move use right. Use handoff(object,from,to) for a held bottle, jar or cube. Check owners and transfer phase with observe. Never issue open or release to simulate a handoff. Wait for independent support before requesting further actions.");
        }
        text
    }
    fn scoped(name: &str) -> bool {
        matches!(
            name,
            "move"
                | "reach"
                | "track"
                | "amend"
                | "slow"
                | "hold"
                | "cancel_action"
                | "request_release"
        )
    }
    pub fn permits(self, name: &str, args: &Value) -> bool {
        if !args.is_object() {
            return false;
        }
        if let Some(arm) = args.get("arm") {
            if !self.bimanual
                || !Self::scoped(name)
                || !matches!(arm.as_str(), Some("left" | "right"))
            {
                return false;
            }
        }
        if name == "handoff" {
            return self.bimanual
                && matches!(args["object"].as_str(), Some("bottle" | "jar" | "cube"))
                && matches!(
                    (args["from"].as_str(), args["to"].as_str()),
                    (Some("left"), Some("right")) | (Some("right"), Some("left"))
                );
        }
        TOOLS.contains(&name) || (self.bimanual && name == "move")
    }
    pub fn declarations(self, non_blocking: bool) -> Vec<Value> {
        self.names()
            .into_iter()
            .map(|name| self.declaration(name, non_blocking))
            .collect()
    }

    fn declaration(self, name: &str, non_blocking: bool) -> Value {
        let fields: &[(&str, &str)] = match name {
            "gaze" => &[("head_pitch", "number"), ("head_yaw", "number")],
            "track" => &[("target_id", "string"), ("delta_position_mm", "array")],
            "reach" | "move" => &[("x", "number"), ("y", "number"), ("z", "number")],
            "amend" => &[
                ("delta_position_mm", "array"),
                ("speed_scale", "number"),
                ("reference_frame", "string"),
            ],
            "slow" => &[("speed_scale", "number")],
            "report" | "request_plan" => &[("text", "string")],
            _ => &[],
        };
        let mut props = json!({"context_version":{"type":"integer"}});
        let mut required = vec!["context_version"];
        for &(key, kind) in fields {
            props[key] = if kind == "array" {
                json!({"type":"array","items":{"type":"number"}})
            } else {
                json!({"type":kind})
            };
        }
        if self.bimanual {
            let side = json!({"type":"string","enum":["left","right"]});
            if Self::scoped(name) {
                props["arm"] = side.clone()
            }
            if matches!(name, "reach" | "move") {
                for k in ["roll", "pitch", "yaw", "duration"] {
                    props[k] = json!({"type":"number"})
                }
                required.extend(["x", "y", "z"]);
            }
            if name == "handoff" {
                props["object"] = json!({"type":"string","enum":["bottle","jar","cube"]});
                props["from"] = side.clone();
                props["to"] = side;
                required.extend(["object", "from", "to"]);
            }
            if name == "request_release" {
                props["target_id"] = json!({"type":"string"})
            }
        }
        let mut decl = json!({"name":name,"parameters":{"type":"object","properties":props,"required":required}});
        if non_blocking {
            decl["behavior"] = json!("NON_BLOCKING")
        } else {
            decl["type"] = json!("function")
        }
        decl
    }
}
