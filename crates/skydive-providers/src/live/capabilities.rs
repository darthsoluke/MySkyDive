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
    pub duplex_control: bool,
}
pub const DUPLEX_TOOLS: [&str; 5] = [
    "grip",
    "dual_reach",
    "bimanual_move",
    "locomote",
    "manipulate",
];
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
            "max_distance_mm",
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
            "stiffness",
            "mobile_follow",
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
            "duration_s",
            "max_travel_mm",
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

fn is_object_optional(name: &str) -> bool {
    matches!(name, "approach_contact" | "compliant_move" | "apply_wrench")
}

pub fn valid_physical(name: &str, args: &Value) -> bool {
    let Some(map) = args.as_object() else {
        return false;
    };
    let obj = match map.get("object") {
        None => None,
        Some(v) => match v.as_str() {
            Some(s) if !s.is_empty() => Some(s),
            _ => return false,
        },
    };
    let target = map.get("target").and_then(Value::as_str);
    let drawer = "dry_bench_4_top";
    if obj.is_some() && target == obj {
        return false;
    }
    let op_ok = match name {
        "slide" => matches!(obj, Some("dry_bench_4_top" | "trolley")),
        "rotate" => matches!(obj, Some("dial" | "oven_2_door")),
        "insert" => {
            obj.is_some()
                && matches!(
                    target,
                    Some(
                        "cup_6"
                            | "cup_7"
                            | "dish_10"
                            | "cylinder_8"
                            | "cylinder_9"
                            | "dry_bench_4_top"
                    )
                )
        }
        "support" => obj == Some(drawer),
        "tool_use" => {
            matches!(obj, Some("marker" | "rod_14" | "fork_15"))
                && matches!(target, Some("button" | "cap_13"))
        }
        "approach_contact" | "compliant_move" | "apply_wrench" => {
            obj.is_some() || map.contains_key("direction")
        }
        _ => false,
    };
    if !op_ok {
        return false;
    }
    map.iter().all(|(k, v)| {
        let k = k.as_str();
        let range = |lo: f64, hi: f64| v.as_f64().is_some_and(|n| (lo..=hi).contains(&n));
        let gt_le = |lo: f64, hi: f64| v.as_f64().is_some_and(|n| n > lo && n <= hi);
        match k {
            "object" => v.as_str().is_some_and(|s| !s.is_empty()),
            "arm" => match name {
                "support" => v == "left",
                _ if is_object_optional(name) => matches!(v.as_str(), Some("left" | "right")),
                _ => v == "right",
            },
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
            "force_n" => gt_le(0., 20.),
            "limit_n" => gt_le(0., 40.),
            "max_distance_mm" => gt_le(0., 500.),
            "duration_s" => gt_le(0., 10.),
            "max_travel_mm" => gt_le(0., 200.),
            "stiffness" => range(50., 4000.),
            "mobile_follow" => v.is_boolean(),
            "torque_nm" => {
                obj.is_none_or(|o| matches!(o, "dial" | "oven_2_door")) && range(-2., 2.)
            }
            "speed_mm_s" => range(5., 350.),
            "angle_deg" => range(-90., 90.) && !range(0., 0.),
            "distance_mm" => range(-300., 300.) && (name != "slide" || !range(0., 0.)),
            "direction" | "tangent" | "offset_mm" | "target_mm" => v.as_array().is_some_and(|a| {
                a.len() == 3
                    && a.iter().all(|x| {
                        x.as_f64()
                            .is_some_and(|x| x.is_finite() && (k != "offset_mm" || x.abs() <= 80.))
                    })
                    && (!matches!(k, "direction" | "tangent")
                        || a.iter().any(|x| x.as_f64().unwrap().abs() > 1e-8))
            }),
            _ => false,
        }
    })
}

pub fn valid_duplex_tool(name: &str, args: &Value) -> bool {
    let Some(map) = args.as_object() else {
        return false;
    };
    let finite = |v: &Value| v.as_f64().is_some_and(f64::is_finite);
    let vec3 = |v: &Value, nonzero: bool| {
        v.as_array().is_some_and(|a| {
            a.len() == 3
                && a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite))
                && (!nonzero || a.iter().any(|x| x.as_f64().unwrap().abs() > 1e-8))
        })
    };
    match name {
        "grip" => {
            let has_target = map.contains_key("gap") || map.contains_key("posture");
            has_target
                && map.iter().all(|(k, v)| match k.as_str() {
                    "context_version" => v.is_u64(),
                    "arm" => matches!(v.as_str(), Some("left" | "right")),
                    "gap" => v.as_f64().is_some_and(|g| (0.0..=94.0).contains(&g)),
                    "posture" => matches!(
                        v.as_str(),
                        Some(
                            "open"
                                | "relaxed"
                                | "pinch"
                                | "hook"
                                | "poke"
                                | "palm_push"
                                | "palm_cup"
                                | "power_wrap"
                                | "tripod"
                        )
                    ),
                    "strength" => v.as_f64().is_some_and(|s| (0.2..=1.5).contains(&s)),
                    "duration" => v.as_f64().is_some_and(|t| (0.02..=5.0).contains(&t)),
                    _ => false,
                })
        }
        "dual_reach" => {
            ["left_x", "left_y", "left_z", "right_x", "right_y", "right_z"]
                .iter()
                .all(|k| map.get(*k).is_some_and(finite))
                && map.iter().all(|(k, v)| match k.as_str() {
                    "context_version" => v.is_u64(),
                    "left_x" | "left_y" | "left_z" | "right_x" | "right_y" | "right_z" => {
                        v.as_f64().is_some_and(|x| x.is_finite() && x.abs() <= 5000.0)
                    }
                    "left_roll" | "left_pitch" | "left_yaw" | "right_roll" | "right_pitch"
                    | "right_yaw" => v.as_f64().is_some_and(|a| a.is_finite() && a.abs() <= 720.0),
                    "duration" => v.as_f64().is_some_and(|t| (0.05..=20.0).contains(&t)),
                    "allow_contact" => v.is_boolean(),
                    "limit_n" => v.as_f64().is_some_and(|f| f > 0.0 && f <= 40.0),
                    _ => false,
                })
        }
        "bimanual_move" => {
            let has_dir = map.get("direction").is_some_and(|v| vec3(v, true))
                || map.get("left_direction").is_some_and(|v| vec3(v, true))
                || map.get("right_direction").is_some_and(|v| vec3(v, true));
            has_dir
                && map.iter().all(|(k, v)| match k.as_str() {
                    "context_version" => v.is_u64(),
                    "object" => v.as_str().is_some_and(|s| !s.is_empty()),
                    "direction" | "left_direction" | "right_direction" => vec3(v, true),
                    "distance_mm" | "left_distance_mm" | "right_distance_mm" => {
                        v.as_f64().is_some_and(|d| d.is_finite() && d.abs() <= 450.0)
                    }
                    "speed_mm_s" => v.as_f64().is_some_and(|s| (5.0..=250.0).contains(&s)),
                    "squeeze_n" => v.as_f64().is_some_and(|f| (0.0..=15.0).contains(&f)),
                    "left_force_n" | "right_force_n" => {
                        v.as_f64().is_some_and(|f| (-15.0..=15.0).contains(&f))
                    }
                    "limit_n" => v.as_f64().is_some_and(|f| f > 0.0 && f <= 40.0),
                    "stiffness" => v.as_f64().is_some_and(|s| (0.0..=5000.0).contains(&s)),
                    _ => false,
                })
        }
        "locomote" => {
            let has_any = [
                "object", "forward", "right", "turn", "x", "y", "yaw", "lift", "waist",
            ]
            .iter()
            .any(|k| map.contains_key(*k));
            let rel = map.contains_key("forward") || map.contains_key("right") || map.contains_key("turn");
            let abs = map.contains_key("x") || map.contains_key("y") || map.contains_key("yaw");
            has_any
                && !(rel && abs)
                && map.iter().all(|(k, v)| match k.as_str() {
                    "context_version" => v.is_u64(),
                    "object" => v.as_str().is_some_and(|s| !s.is_empty()),
                    "forward" | "right" | "x" | "y" => {
                        v.as_f64().is_some_and(|d| d.is_finite() && d.abs() <= 5000.0)
                    }
                    "turn" | "yaw" => v.as_f64().is_some_and(|a| a.is_finite() && a.abs() <= 360.0),
                    "lift" => v.as_f64().is_some_and(|l| (0.0..=600.0).contains(&l)),
                    "waist" => v.as_f64().is_some_and(|w| (-60.0..=60.0).contains(&w)),
                    "duration" => v.as_f64().is_some_and(|t| (0.05..=20.0).contains(&t)),
                    _ => false,
                })
        }
        "manipulate" => {
            let Some(op) = map.get("op").and_then(Value::as_str) else {
                return false;
            };
            let op_ok = matches!(
                op,
                "pick"
                    | "place"
                    | "transfer"
                    | "return"
                    | "weigh"
                    | "optical"
                    | "throw"
                    | "drop"
                    | "inspect"
                    | "fold"
                    | "unfold"
            );
            let has_obj = map
                .get("object")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty());
            let target_ok = if op == "transfer" {
                map.get("target")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
            } else {
                map.get("target").is_none_or(|v| v.is_null() || v.as_str().is_some())
            };
            op_ok
                && has_obj
                && target_ok
                && map.iter().all(|(k, v)| {
                    if v.is_null() {
                        return !matches!(k.as_str(), "context_version" | "op" | "object");
                    }
                    match k.as_str() {
                        "context_version" => v.is_u64(),
                        "op" => v.is_string(),
                        "object" | "target" => v.as_str().is_some_and(|s| !s.is_empty()),
                        "arm" => matches!(v.as_str(), Some("left" | "right")),
                        "strategy" => matches!(
                            v.as_str(),
                            Some("wrap" | "power" | "tripod" | "precision")
                        ),
                        "part" => matches!(v.as_str(), Some("all" | "left" | "right" | "bottom")),
                        "x" | "y" | "z" => {
                            v.as_f64().is_some_and(|n| n.is_finite() && n.abs() <= 5000.0)
                        }
                        "direction" => vec3(v, true),
                        "speed" => v
                            .as_f64()
                            .is_some_and(|s| s.is_finite() && (100.0..=5000.0).contains(&s)),
                        _ => false,
                    }
                })
        }
        _ => false,
    }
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
        if self.duplex_control {
            flags.push("duplex_control");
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
        if self.duplex_control {
            tools.extend(DUPLEX_TOOLS)
        }
        tools
    }
    pub fn policy(self) -> String {
        if self.duplex_control {
            return concat!(
                "You are the real-time full-duplex embodied controller for the simulated G1 humanoid robot. ",
                "Operate the simulated robot only on user orders and act IMMEDIATELY with direct tools—NEVER call request_plan for normal manipulation, picking, placing, transferring, weighing, optical measuring, wrist rotation, drawer/door opening, or dual-arm tasks. ",
                "Use observe(context_version=0) if needed to read current context_version, then echo that integer in each call. ",
                "Units: mm in table coordinates, degrees, seconds, Newtons, speed_scale 0.1..1. ",
                "gaze moves the robot head only. track follows tracking_tray. request_release asks the local support guard. ",
                "Direct fast tools you own: ",
                "1) manipulate(op=pick|place|transfer|return|weigh|optical|throw|drop|inspect|fold|unfold, object, target?, arm?, strategy?, x?, y?, z?) executes bench and free-body tasks immediately (pick/transfer/weigh/optical/return/throw/drop/fold/inspect) using exact IDs from bench_objects or visible_objects (e.g. bottle, jar, cube, station_a, station_b, station_c, left_palm, right_palm, shirt, marker, dry_bench_4_top). To place an object into the other hand's open upturned palm, call manipulate(op=transfer, object=..., target=left_palm|right_palm). ",
                "2) dual_reach(left_x,left_y,left_z,right_x,right_y,right_z, ..., allow_contact?, limit_n?) moves both arms simultaneously in one call. ",
                "3) reach / move(arm=left|right, x, y, z, roll?, pitch?, yaw?, duration?, allow_contact?, limit_n?) moves one arm; for in-place wrist rotation while holding an object, keep current tcp_mm x/y/z and pass continuous yaw (e.g. yaw=720 for two turns) instead of changing hand finger mode. ",
                "4) grip(arm=left|right, gap or posture=open|relaxed|pinch|hook|poke|palm_push|palm_cup|power_wrap|tripod, strength?, duration?) controls either 22-DoF hand directly. ",
                "5) bimanual_move(direction or left_direction/right_direction, distance_mm, squeeze_n?) runs synchronized two-handed carry or stabilize-and-pull. ",
                "6) locomote(object or forward/right/turn or x/y/yaw/lift/waist) moves G1 anywhere in the room. ",
                "7) handoff(object, from, to) transfers a held bottle, jar or cube between left and right hands (never fake handoff with open/drop). ",
                "8) Physical tools (slide, rotate, insert, support, tool_use, approach_contact, compliant_move, apply_wrench) operate drawers, oven doors, buttons, dials, trolleys, and arbitrary room objects by real contact; open dry_bench_4_top with slide then call manipulate(op=inspect, object=dry_bench_4_top) before picking hidden interior items. ",
                "You may fire concurrent left+right arm or hand tool calls back-to-back without waiting. Read live tcp_mm, left_tcp_mm, held, and active_contacts returned in every tool result and adapt immediately. Never infer completion from acceptance. Keep verbal replies ultra-brief (one short sentence in the user's language) and execute tools right away."
            )
            .to_owned();
        }
        let mut text = POLICY.to_owned();
        if self.bimanual {
            text.push_str(" Use arm left or right to operate one side. Default reach and move use right. Use handoff(object,from,to) for a held bottle, jar or cube. Check owners and transfer phase with observe. Never issue open or release to simulate a handoff. Wait for independent support before requesting further actions.");
        }
        if self.physical_ops {
            text.push_str(" Use physical tools on observed IDs, or call object-free approach_contact, compliant_move, apply_wrench with a 3D direction and arm (left or right), or reach/move with allow_contact and limit_n to physically probe and manipulate room objects. slide opens or closes the drawer. Ask request_plan to inspect an open drawer before identifying contents, and for pick or place. Use observe to inspect nearby_geometry, active_contacts, stroke, angle and failure stage. Never infer success from acceptance.");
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
        if DUPLEX_TOOLS.contains(&name) {
            return self.duplex_control && valid_duplex_tool(name, args);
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
        if matches!(name, "reach" | "move") {
            if let Some(ac) = args.get("allow_contact") {
                if !ac.is_boolean() {
                    return false;
                }
            }
            if let Some(ln) = args.get("limit_n") {
                if !ln.as_f64().is_some_and(|n| n > 0.0 && n <= 40.0) {
                    return false;
                }
            }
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
            "reach" | "move" => &[
                ("x", "number"),
                ("y", "number"),
                ("z", "number"),
                ("allow_contact", "boolean"),
                ("limit_n", "number"),
            ],
            "amend" => &[
                ("delta_position_mm", "array"),
                ("speed_scale", "number"),
                ("reference_frame", "string"),
            ],
            "slow" => &[("speed_scale", "number")],
            "report" | "request_plan" => &[("text", "string")],
            "grip" => &[
                ("arm", "string"),
                ("gap", "number"),
                ("posture", "string"),
                ("strength", "number"),
                ("duration", "number"),
            ],
            "dual_reach" => &[
                ("left_x", "number"),
                ("left_y", "number"),
                ("left_z", "number"),
                ("right_x", "number"),
                ("right_y", "number"),
                ("right_z", "number"),
                ("left_roll", "number"),
                ("left_pitch", "number"),
                ("left_yaw", "number"),
                ("right_roll", "number"),
                ("right_pitch", "number"),
                ("right_yaw", "number"),
                ("duration", "number"),
                ("allow_contact", "boolean"),
                ("limit_n", "number"),
            ],
            "bimanual_move" => &[
                ("object", "string"),
                ("direction", "array"),
                ("left_direction", "array"),
                ("right_direction", "array"),
                ("distance_mm", "number"),
                ("left_distance_mm", "number"),
                ("right_distance_mm", "number"),
                ("speed_mm_s", "number"),
                ("squeeze_n", "number"),
                ("left_force_n", "number"),
                ("right_force_n", "number"),
                ("limit_n", "number"),
                ("stiffness", "number"),
            ],
            "locomote" => &[
                ("object", "string"),
                ("forward", "number"),
                ("right", "number"),
                ("turn", "number"),
                ("x", "number"),
                ("y", "number"),
                ("yaw", "number"),
                ("lift", "number"),
                ("waist", "number"),
                ("duration", "number"),
            ],
            "manipulate" => &[
                ("op", "string"),
                ("object", "string"),
                ("target", "string"),
                ("arm", "string"),
                ("strategy", "string"),
                ("part", "string"),
                ("x", "number"),
                ("y", "number"),
                ("z", "number"),
                ("direction", "array"),
                ("speed", "number"),
            ],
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
        if name == "grip" {
            props["arm"] = json!({"type":"string","enum":["left","right"]});
            props["posture"] = json!({"type":"string","enum":["open","relaxed","pinch","hook","poke","palm_push","palm_cup","power_wrap","tripod"]});
        }
        if name == "dual_reach" {
            required.extend(["left_x", "left_y", "left_z", "right_x", "right_y", "right_z"]);
        }
        if name == "manipulate" {
            props["op"] = json!({"type":"string","enum":["pick","place","transfer","return","weigh","optical","throw","drop","inspect","fold","unfold"]});
            props["arm"] = json!({"type":"string","enum":["left","right"]});
            props["strategy"] = json!({"type":"string","enum":["wrap","power","tripod","precision"]});
            props["part"] = json!({"type":"string","enum":["all","left","right","bottom"]});
            required.extend(["op", "object"]);
        }
        if PHYSICAL.contains(&name) {
            if !is_object_optional(name) {
                required.push("object");
            }
            props["object"] = json!({"type":"string"});
            props["arm"] = if is_object_optional(name) {
                json!({"type":"string","enum":["left","right"]})
            } else {
                json!({"type":"string","enum":[if name=="support"{"left"}else{"right"}]})
            };
            for &k in parameters(name) {
                props[k] = match k {
                    "target" => {
                        required.push("target");
                        json!({"type":"string"})
                    }
                    "part" | "action" => json!({"type":"string"}),
                    "mobile_follow" => json!({"type":"boolean"}),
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
