//! Simulator-only bridge: one image and sensor snapshot in, one Cartesian command out.
use crate::config::GuiConfig;
use anyhow::{ensure, Context, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use skydive_providers::{
    load_env_credentials, FrameAttachment, ImageFormat, ModelProvider, ModelStreamEvent,
    ModelTurnInput, OpenAiCompatProvider, ProviderSpec, ProviderVendor,
};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const POLICY: &str = r#"Control an isolated MuJoCo robot simulator. Pick the orange cube, lift it with BOTH pads, carry it to the turquoise goal, release it gently on the table, then retract vertically. Use only the latest measurement and camera frame. Units are millimetres. TCP is the center between pad faces. Table Z=0. A resting cube has center Z=23. Use Z=23 to grasp, Z=24 to set down and Z=140 for clearance. Use the actual block XY when picking and target XY when placing. Tolerate 2 mm sensor deviation. Horizontal moves are allowed only at clearance height. Do not open while carrying in midair. If both pads are in contact keep them closed until at the goal at table level. If you miss, reopen. After successful release (lifted=true, jaw_open=true, block at goal), retract above the goal. The simulator detects success. Return ONLY the next single operation as JSON. Allowed forms: {"op":"move","x":0,"y":0,"z":140}, {"op":"open"}, {"op":"close"}. No sequences or explanations."#;

#[derive(Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
enum Action {
    Move { x: f64, y: f64, z: f64 },
    Open {},
    Close {},
}

#[derive(Deserialize, Serialize)]
struct Sensors {
    tcp_mm: [f64; 3],
    block_mm: [f64; 3],
    target_xy_mm: [f64; 2],
    jaw_open: bool,
    gap_mm: f64,
    both_pads: bool,
    lifted: bool,
    stable_ms: u64,
    success: bool,
}
#[derive(Deserialize)]
struct Request {
    id: u64,
    jpeg: String,
    width: u32,
    height: u32,
    state: Sensors,
    previous: Vec<Action>,
}

fn check(action: &Action, s: &Sensors) -> Result<()> {
    ensure!(!s.success, "trial complete");
    match action {
        Action::Move { x, y, z } => {
            ensure!(
                (-230.0..=230.0).contains(x)
                    && (-168.0..=48.0).contains(y)
                    && (22.0..=190.0).contains(z),
                "outside workspace"
            );
            let [px, py, pz] = s.tcp_mm;
            ensure!(
                (x - px).hypot(y - py) <= 4. || pz.min(*z) >= 95.,
                "lift vertically before translating"
            );
        }
        Action::Open {} => ensure!(
            !s.both_pads || s.block_mm[2] <= 31.,
            "refusing to drop the load from height"
        ),
        Action::Close {} => ensure!(s.jaw_open, "jaws already closed"),
    }
    Ok(())
}

async fn decide(provider: &OpenAiCompatProvider, req: Request) -> Result<serde_json::Value> {
    let start = Instant::now();
    let mut turn = ModelTurnInput::from_prompt(
        json!({"sensors":req.state,"completed_actions":req.previous}).to_string(),
    );
    turn.frame = Some(FrameAttachment {
        format: ImageFormat::Jpeg,
        data_base64: req.jpeg,
        width: req.width,
        height: req.height,
    });
    let mut stream = provider.stream_turn(turn).await?;
    let mut text = String::new();
    while let Some(event) = stream.next().await {
        match event? {
            ModelStreamEvent::TextDelta(s) => text.push_str(&s),
            ModelStreamEvent::Done { .. } => {
                let action: Action = serde_json::from_str(&text).context("invalid arm command")?;
                check(&action, &req.state)?;
                return Ok(json!({"id":req.id,"action":action,"ms":start.elapsed().as_millis()}));
            }
            _ => {}
        }
    }
    anyhow::bail!("incomplete response")
}

pub async fn serve() -> Result<()> {
    let (cfg, _) = GuiConfig::load_or_default()?;
    let profile = cfg.deepseek();
    let key = load_env_credentials()
        .deepseek_api_key
        .or_else(|| profile.map(|p| p.api_key.clone()))
        .filter(|s| !s.is_empty())
        .context("请在 MySkyDive 中配置 DeepSeek API Key")?;
    let vendor = ProviderVendor::DeepSeek;
    let provider = OpenAiCompatProvider::new_with_proxy(
        ProviderSpec::new(vendor, "deepseek-flash"),
        vendor.default_base_url().unwrap(),
        Some(key),
        profile.map(|p| p.proxy_url.as_str()),
    )?
    .with_simulator_prompt(POLICY);
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut out = tokio::io::stdout();
    while let Some(line) = lines.next_line().await? {
        let req: Request = serde_json::from_str(&line)?;
        let id = req.id;
        let reply =
            match tokio::time::timeout(Duration::from_secs(18), decide(&provider, req)).await {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => json!({"id":id,"error":e.to_string()}),
                Err(_) => json!({"id":id,"error":"DeepSeek timeout"}),
            };
        out.write_all(format!("{reply}\n").as_bytes()).await?;
        out.flush().await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_unsafe_or_non_simulator_actions() {
        let s = Sensors {
            tcp_mm: [12., 0., 24.],
            block_mm: [12., 0., 80.],
            target_xy_mm: [160., 0.],
            jaw_open: false,
            gap_mm: 46.,
            both_pads: true,
            lifted: true,
            stable_ms: 0,
            success: false,
        };
        assert!(check(
            &Action::Move {
                x: 12.,
                y: 0.,
                z: 140.
            },
            &s
        )
        .is_ok());
        assert!(check(
            &Action::Move {
                x: 160.,
                y: 0.,
                z: 140.
            },
            &s
        )
        .is_err());
        assert!(check(&Action::Open {}, &s).is_err());
        assert!(serde_json::from_str::<Action>(r#"{"op":"press","key":"enter"}"#).is_err());
    }
}
