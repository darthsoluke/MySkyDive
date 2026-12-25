//! Simulation-only service. The socket task owns no control authority.
use super::{
    live_protocol::*, live_tools::Registry, load_env_credentials, profile, GuiConfig,
    ProviderVendor,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use skydive_media::{keyword_stop::is_stop, live_audio::LiveAudio};
use skydive_providers::live::{Capabilities, Session};
use std::io::{BufRead, Write};
use tokio::sync::{mpsc, watch};
use tokio::time::{interval, timeout, Duration, Instant, MissedTickBehavior};

fn credential(model: &str) -> String {
    if model == "gpt-realtime-2.1" {
        let cfg = GuiConfig::load_or_default().unwrap_or_default().0;
        return profile(&cfg, &load_env_credentials(), ProviderVendor::OpenAi).api_key;
    }
    let cfg = GuiConfig::load_or_default().unwrap_or_default().0;
    profile(&cfg, &load_env_credentials(), ProviderVendor::Gemini).api_key
}
fn emit(v: Value) {
    let mut w = std::io::stdout().lock();
    if writeln!(w, "{v}").and_then(|_| w.flush()).is_err() {
        std::process::exit(0)
    }
}
fn error() -> Value {
    json!({"v":1,"type":"error","message":"invalid live request or expired context"})
}

struct Wire {
    caps: Capabilities,
    commands: mpsc::Receiver<Value>,
    audio: tokio::sync::broadcast::Receiver<Value>,
    frame: watch::Receiver<Value>,
    incoming: mpsc::Sender<Value>,
}
async fn socket(model: String, key: String, mut wire: Wire) {
    let mut resume = None;
    loop {
        let connect = timeout(
            Duration::from_secs(12),
            Session::connect_with(&model, &key, resume.as_deref(), wire.caps),
        )
        .await;
        let Ok(Ok(mut session)) = connect else {
            let _ = wire
                .incoming
                .send(json!({"type":"error","message":"Live connection or handshake failed"}))
                .await;
            return;
        };
        if wire
            .incoming
            .send(json!({"type":"connected","tools":wire.caps.names(),"capabilities":wire.caps.flags()}))
            .await
            .is_err()
        {
            return;
        }
        let mut video = interval(Duration::from_millis(400));
        video.set_missed_tick_behavior(MissedTickBehavior::Skip);
        loop {
            let packet = tokio::select! {
                v = wire.commands.recv() => match v {
                    Some(v) => v,
                    None => return,
                },
                a = wire.audio.recv() => match a {
                    Ok(a) => a,
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => return,
                },
                _ = video.tick() => {
                    if !wire.frame.has_changed().unwrap_or(false) {continue}
                    wire.frame.borrow_and_update().clone()
                },
                event = session.recv() => match event {
                    Ok(v) if v["type"]=="reconnecting" => break,
                    Ok(v) => {
                        let closed=v["type"]=="closed";
                        if wire.incoming.send(v).await.is_err() || closed {return}
                        continue
                    }
                    Err(_) => break,
                }
            };
            if !matches!(
                timeout(Duration::from_secs(2), session.send(packet)).await,
                Ok(Ok(()))
            ) {
                break;
            }
        }
        resume = session.resume.clone();
        drop(session);
        if wire
            .incoming
            .send(json!({"type":"reconnecting"}))
            .await
            .is_err()
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
        while wire.commands.try_recv().is_ok() {}
        let _ = wire.frame.borrow_and_update();
        wire.audio = wire.audio.resubscribe();
    }
}

struct Bridge {
    caps: Capabilities,
    state: Value,
    connected: bool,
    advertised: bool,
    registry: Registry,
    device: Option<LiveAudio>,
    pipe: bool,
    commands: mpsc::Sender<Value>,
    audio: tokio::sync::broadcast::Sender<Value>,
    frame: watch::Sender<Value>,
    incoming: mpsc::Receiver<Value>,
    job: tokio::task::JoinHandle<()>,
    last_audio: Instant,
    interactions: bool,
    duplex: bool,
    stream: Value,
    played: u64,
}
impl Drop for Bridge {
    fn drop(&mut self) {
        self.job.abort()
    }
}
impl Bridge {
    fn open(v: &Value) -> Result<Self, &'static str> {
        let model = v["model"].as_str().unwrap();
        let key = credential(model);
        if key.trim().is_empty() {
            return Err("Live API key unavailable");
        }
        let sample_rate = if model == "gpt-realtime-2.1" { 24000 } else { 16000 };
        let device = match v["audio_mode"].as_str().unwrap_or("off") {
            "device" => Some(LiveAudio::open(sample_rate).map_err(|_| "Audio device unavailable")?),
            "auto" => LiveAudio::open(sample_rate).ok(),
            _ => None,
        };
        let (commands, rx) = mpsc::channel(64);
        let (audio, a) = tokio::sync::broadcast::channel(12);
        let (frame, f) = watch::channel(Value::Null);
        let (tx, incoming) = mpsc::channel(64);
        let caps = capabilities(v);
        let job = tokio::spawn(socket(
            model.into(),
            key,
            Wire {
                caps,
                commands: rx,
                audio: a,
                frame: f,
                incoming: tx,
            },
        ));
        Ok(Self {
            state: stamp(v),
            connected: false,
            advertised: false,
            caps,
            registry: Registry::new(caps),
            device,
            pipe: v["audio_mode"] == "pipe",
            commands,
            audio,
            frame,
            incoming,
            job,
            last_audio: Instant::now(),
            interactions: matches!(model, "gemini-live-1" | "gemini-live-duplex-1"),
            duplex: model == "gemini-live-duplex-1",
            stream: Value::Null,
            played: 0,
        })
    }
    fn out(&self, v: Value) {
        emit(tagged(v, &self.state))
    }
    fn send(&self, v: Value) -> bool {
        self.commands.try_send(v).is_ok()
    }
    fn clear(&mut self) -> u64 {
        for e in self.registry.drain() {
            self.out(e)
        }
        self.stream = Value::Null;
        self.device
            .as_ref()
            .map_or_else(|| std::mem::take(&mut self.played), LiveAudio::interrupt)
    }
    fn tick(&mut self) -> bool {
        if self.device.as_ref().is_some_and(|d| d.stopped()) {
            return true;
        }
        if !self.connected {
            return false;
        }
        let mut pcm = self.device.as_ref().map(|d| d.drain()).unwrap_or_default();
        if pcm.is_empty()
            && self.duplex
            && self.last_audio.elapsed() >= Duration::from_millis(200)
        {
            pcm.resize(6400, 0)
        }
        if !pcm.is_empty() {
            self.last_audio = Instant::now();
            let _ = self
                .audio
                .send(json!({"op":"live_audio","data":STANDARD.encode(pcm)}));
        }
        false
    }
    fn inbound(&mut self, mut v: Value) -> bool {
        if v["type"] != "audio_out" && sensitive(&v) {
            return true;
        }
        match v["type"].as_str().unwrap_or_default() {
            "connected" => {
                self.connected = true;
            }
            "reconnecting" => {
                self.clear();
                self.registry = Registry::new(self.caps);
                self.connected = false;
                self.advertised = false;
                self.state["generation"] = json!(self.state["generation"].as_u64().unwrap() + 1);
            }
            "tool_call" => {
                let Some(ack) = self.registry.start(&mut v, &self.state) else {
                    return true;
                };
                let accepted = ack["result"]["accepted"] == true;
                if !self.advertised {
                    self.registry.cancel(v["call_id"].as_str().unwrap());
                    return self.send(json!({"op":"live_tool_result","call_id":v["call_id"],"name":v["name"],"result":{"accepted":false,"reason":"waiting for robot state"}}));
                }
                if (!accepted || (v["name"] != "observe" && !self.interactions)) && !self.send(ack) {
                    return false;
                }
                if !accepted {
                    return true;
                }
            }
            "tool_cancelled" => self
                .registry
                .cancel(v["call_id"].as_str().unwrap_or_default()),
            "interrupted" => {
                let ms = self.clear();
                if !self.send(json!({"op":"live_interrupt","scope":"speech","played_ms":ms})) {
                    return false;
                }
            }
            "audio_out" => {
                if let Some(d) = &self.device {
                    let id = v.get("item_id").unwrap_or(&v["stream_id"]);
                    if id != &self.stream {
                        d.reset_clock();
                        self.stream = id.clone();
                    }
                    if let Ok(bytes) = STANDARD.decode(v["data"].as_str().unwrap_or_default()) {
                        d.play(&bytes)
                    }
                    return true;
                }
                if !self.pipe {
                    return true;
                }
            }
            "error" => {
                self.out(json!({"type":"error","message":"Live provider error"}));
                return false;
            }
            _ => {}
        }
        self.out(v);
        true
    }
    fn input(&mut self, mut v: Value) -> bool {
        if !self.connected
            || v["live_id"] != self.state["live_id"]
            || v["generation"] != self.state["generation"]
        {
            self.out(error());
            return true;
        }
        if v["op"] == "live_event" {
            if v["context_version"].as_u64() <= self.state["context_version"].as_u64()
                || v["epoch"].as_u64() < self.state["epoch"].as_u64()
            {
                self.out(error());
                return true;
            }
            let hard_fence = !self.caps.duplex_control || v["epoch"] != self.state["epoch"];
            if hard_fence {
                for e in self.registry.drain() {
                    self.out(e)
                }
            }
            let generation = self.state["generation"].clone();
            self.advertised = true;
            self.state = stamp(&v);
            self.state["generation"] = generation;
            v["text"] = json!(format!(
                "{} {}",
                self.state,
                v["text"].as_str().unwrap_or_default()
            ));
            return self.send(v);
        }
        let stamp_ok = if self.caps.duplex_control
            && matches!(
                v["op"].as_str(),
                Some("live_tool_result" | "live_frame" | "live_text" | "live_audio")
            ) {
            v["live_id"] == self.state["live_id"]
                && v["generation"] == self.state["generation"]
                && v["epoch"] == self.state["epoch"]
        } else {
            matches(&v, &self.state)
        };
        if !stamp_ok {
            self.out(error());
            return true;
        }
        match v["op"].as_str().unwrap_or_default() {
            "live_frame" => {
                if v["data"].as_str().is_some_and(|d| d.starts_with("/9j/")) {
                    self.frame.send_replace(v);
                } else {
                    self.out(error())
                }
            }
            "live_audio" if self.pipe => {
                if v["data"].as_str().is_some_and(|x| {
                    x.len() < 128000 && STANDARD.decode(x).is_ok_and(|b| b.len() % 2 == 0)
                }) {
                    self.last_audio = Instant::now();
                    let _ = self.audio.send(v);
                } else {
                    self.out(error())
                }
            }
            "live_interrupt" => {
                self.played = v["played_ms"].as_u64().unwrap_or(0);
                v["played_ms"] = json!(self.clear());
                self.out(json!({"type":"interrupted","scope":v["scope"]}));
                return self.send(v);
            }
            "live_tool_result" if self.registry.finish(&v, &self.state) => {
                if self.interactions || v["name"] == "observe" {
                    v["result"]["context_version"] = self.state["context_version"].clone();
                    return self.send(v);
                }
                return self.send(json!({"op":"live_event","text":format!("completion {} {}",v["call_id"],v["result"])}));
            }
            "live_text" if !self.duplex => return self.send(v),
            _ => self.out(error()),
        }
        true
    }
}
pub async fn serve() -> anyhow::Result<()> {
    let (tx, mut input) = mpsc::channel(64);
    let (urgent, mut stops) = mpsc::channel(4);
    let (frames, mut latest) = watch::channel(Value::Null);
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            let v = parse(&line).unwrap_or_default();
            if v["op"] == "live_frame" {
                frames.send_replace(v);
                continue;
            }
            let stop = v["op"] == "live_interrupt" && v["scope"] == "stop"
                || v["op"] == "live_text" && is_stop(v["text"].as_str().unwrap_or_default());
            if (if stop { &urgent } else { &tx }).blocking_send(v).is_err() {
                return;
            }
        }
    });
    let mut active: Option<Bridge> = None;
    let mut tick = interval(Duration::from_millis(10));
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut stats = interval(Duration::from_secs(5));
    loop {
        let v = tokio::select! {
            biased;
            Some(v) = stops.recv() => v,
            _ = tick.tick() => {
                if !active.as_mut().is_some_and(Bridge::tick){continue}
                json!({"op":"live_interrupt","scope":"stop"})
            },
            _ = stats.tick() => {
                if let Some(b)=&active {
                    b.out(json!({"type":"stats","connected":b.connected,"queued_audio":b.audio.len(),"queued_commands":64-b.commands.capacity()}))
                }
                continue
            }
            v = input.recv() => match v {None=>break,Some(v)=>v},
            event = async{active.as_mut().unwrap().incoming.recv().await}, if active.is_some() => {
                let b=active.as_mut().unwrap();
                if event.is_some_and(|v|v["type"]!="closed" && b.inbound(v)){continue}
                json!({"op":"live_close"})
            },
            Ok(()) = latest.changed() => latest.borrow_and_update().clone(),
        };
        let state = active
            .as_ref()
            .map(|b| b.state.clone())
            .unwrap_or_else(|| stamp(&v));
        if v["op"] == "live_providers" {
            let caps = capabilities(&v);
            emit(
                json!({"type":"providers","v":1,"models":MODELS,"capabilities":caps.flags(),"tools":caps.names()}),
            );
            continue;
        }
        if v["op"] == "live_close"
            || v["op"] == "live_interrupt" && v["scope"] == "stop"
            || v["op"] == "live_text" && is_stop(v["text"].as_str().unwrap_or_default())
        {
            if v["op"] != "live_close" {
                emit(tagged(json!({"type":"local_stop"}), &state))
            }
            if let Some(mut b) = active.take() {
                b.clear();
                drop(b)
            }
            emit(tagged(json!({"type":"closed"}), &state));
            break;
        }
        if v["op"] == "live_open" && active.is_none() {
            match Bridge::open(&v) {
                Ok(b) => {
                    let has_mic = b.device.is_some();
                    b.out(json!({"type":"audio_status","mic":has_mic}));
                    active = Some(b);
                }
                Err(message) => {
                    emit(tagged(json!({"type":"error","message":message}), &state));
                    emit(tagged(json!({"type":"closed"}), &state));
                    break;
                }
            }
        } else if let Some(b) = &mut active {
            if !b.input(v) {
                b.out(error());
                b.out(json!({"type":"closed"}));
                break;
            }
        } else if v["op"] == "live_interrupt" {
            emit(tagged(
                json!({"type":"interrupted","scope":v["scope"],"connected":false}),
                &state,
            ))
        } else {
            emit(tagged(error(), &state))
        }
    }
    Ok(())
}
