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
    pub physical_ops: bool,
}
pub const PHYSICAL: [&str; 8] = [
    "approach_contact",
    "compliant_move",
    "apply_wrench",
    "slide",
    "rotate",
    "insert",
    "support",
    "tool_use",
];

fn parameters(name: &str) -> &'static [&'static str] {
    match name {
        "approach_contact" => &[
            "part",
            "direction",
            "target_mm",
            "speed_mm_s",
            "force_n",
            "limit_n",
            "offset_mm",
        ],
        "compliant_move" => &[
            "part",
            "direction",
            "tangent",
            "target_mm",
            "distance_mm",
            "speed_mm_s",
            "force_n",
            "limit_n",
            "offset_mm",
        ],
        "apply_wrench" => &[
            "part",
            "direction",
            "target_mm",
            "speed_mm_s",
            "force_n",
            "torque_nm",
            "limit_n",
            "offset_mm",
        ],
        "slide" => &[
            "part",
            "action",
            "distance_mm",
            "speed_mm_s",
            "limit_n",
            "offset_mm",
        ],
        "rotate" => &[
            "part",
            "action",
            "angle_deg",
            "speed_mm_s",
            "limit_n",
            "offset_mm",
        ],
        "insert" => &["target", "target_mm"],
        "support" => &["action"],
        "tool_use" => &["target", "offset_mm", "limit_n"],
        _ => &[],
    }
}

pub fn valid_physical(name: &str, args: &Value) -> bool {
    let Some(obj) = args["object"].as_str() else {
        return false;
    };
    let target = args["target"].as_str();
    let drawer = "dry_bench_4_top";
    if obj.is_empty()
        || target == Some(obj)
        || !match name {
            "slide" => matches!(obj, "dry_bench_4_top" | "trolley"),
            "rotate" => matches!(obj, "dial" | "oven_2_door"),
            "insert" => matches!(
                target,
                Some(
                    "cup_6" | "cup_7" | "dish_10" | "cylinder_8" | "cylinder_9" | "dry_bench_4_top"
                )
            ),
            "support" => obj == drawer,
            "tool_use" => {
                matches!(obj, "marker" | "rod_14" | "fork_15")
                    && matches!(target, Some("button" | "cap_13"))
            }
            "approach_contact" | "apply_wrench" | "compliant_move" => true,
            _ => false,
        }
    {
        return false;
    }
    args.as_object().unwrap().iter().all(|(k, v)| {
        let k = k.as_str();
        let range = |lo: f64, hi: f64| v.as_f64().is_some_and(|n| (lo..=hi).contains(&n));
        match k {
            "object" => v.is_string(),
            "arm" => v == if name == "support" { "left" } else { "right" },
            "context_version" => v.is_u64(),
            _ if !parameters(name).contains(&k) => false,
            "part" | "target" => v.as_str().is_some_and(|s| !s.is_empty()),
            "action" => {
                if name == "support" {
                    v == "hold" || v == "release"
                } else {
                    v == "open" || v == "close"
                }
            }
            "force_n" => range(0., 20.) && !range(0., 0.),
            "limit_n" => range(0., 40.) && !range(0., 0.),
            "torque_nm" => matches!(obj, "dial" | "oven_2_door") && range(-2., 2.),
            "speed_mm_s" => range(5., 350.),
            "angle_deg" => range(-90., 90.) && !range(0., 0.),
            "distance_mm" => range(-300., 300.) && (name != "slide" || !range(0., 0.)),
            _ => v.as_array().is_some_and(|a| {
                a.len() == 3
                    && a.iter().all(|x| {
                        x.as_f64()
                            .is_some_and(|x| x.is_finite() && (k != "offset_mm" || x.abs() <= 80.))
                    })
                    && (!matches!(k, "direction" | "tangent")
                        || a.iter().any(|x| x.as_f64().unwrap().abs() > 1e-8))
            }),
        }
    })
}

impl Capabilities {
    pub fn flags(self) -> Vec<&'static str> {
        let mut flags = vec![];
        if self.bimanual {
            flags.push("bimanual");
        }
        if self.physical_ops {
            flags.push("physical_ops");
        }
        flags
    }

    pub fn names(self) -> Vec<&'static str> {
        let mut tools = TOOLS.to_vec();
        if self.bimanual {
            tools.extend(["move", "handoff"])
        }
        if self.physical_ops {
            tools.extend(PHYSICAL)
        }
        tools
    }
    pub fn policy(self) -> String {
        let mut text = POLICY.to_owned();
        if self.bimanual {
            text.push_str(" Use arm left or right to operate one side. Default reach and move use right. Use handoff(object,from,to) for a held bottle, jar or cube. Check owners and transfer phase with observe. Never issue open or release to simulate a handoff. Wait for independent support before requesting further actions.");
        }
        if self.physical_ops {
            text.push_str(" Use physical tools only on observed IDs. slide opens or closes the drawer. Ask request_plan to inspect an open drawer before identifying contents, and for pick or place. Use observe to verify actual contact, stroke, angle and failure stage. Never infer success from acceptance.");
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
        if PHYSICAL.contains(&name) {
            return self.physical_ops && valid_physical(name, args);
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
        if PHYSICAL.contains(&name) {
            required.push("object");
            props["object"] = json!({"type":"string"});
            props["arm"] =
                json!({"type":"string","enum":[if name=="support"{"left"}else{"right"}]});
            for &k in parameters(name) {
                props[k] = match k {
                    "target" => {
                        required.push("target");
                        json!({"type":"string"})
                    }
                    "part" | "action" => json!({"type":"string"}),
                    "direction" | "tangent" | "offset_mm" | "target_mm" => {
                        json!({"type":"array","items":{"type":"number"}})
                    }
                    _ => json!({"type":"number"}),
                };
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
