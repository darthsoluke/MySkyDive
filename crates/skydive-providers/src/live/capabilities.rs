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
pub fn declarations(non_blocking: bool) -> Vec<Value> {
    TOOLS.iter().map(|&name|{
        let fields:&[(&str,&str)]=match name{
            "gaze"=>&[("head_pitch","number"),("head_yaw","number")],
            "track"=>&[("target_id","string"),("delta_position_mm","array")],"reach"=>&[("x","number"),("y","number"),("z","number")],
            "amend"=>&[("delta_position_mm","array"),("speed_scale","number"),("reference_frame","string")],
            "slow"=>&[("speed_scale","number")],
            "report"|"request_plan"=>&[("text","string")],
            _=>&[],
        };
        let mut props=json!({"context_version":{"type":"integer"}});
        for &(key,kind) in fields{
            props[key]=if kind=="array"{json!({"type":"array","items":{"type":"number"}})}else{json!({"type":kind})};
        }
        let mut decl=json!({"name":name,"parameters":{"type":"object","properties":props,"required":["context_version"]}});
        if non_blocking{decl["behavior"]=json!("NON_BLOCKING")}else{decl["type"]=json!("function")}
        decl
    }).collect()
}
