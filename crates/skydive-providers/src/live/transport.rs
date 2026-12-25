use super::{
    gemini_duplex, gemini_live, openai_realtime,
    protocol::{Events, Model},
    Capabilities,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::{
    net::TcpStream,
    time::{timeout, Duration, Instant},
};
use tokio_tungstenite::{
    connect_async_with_config,
    tungstenite::{client::IntoClientRequest, protocol::WebSocketConfig, Message},
    MaybeTlsStream, WebSocketStream,
};

type Ws = WebSocketStream<MaybeTlsStream<TcpStream>>;
pub struct Session {
    ws: Ws,
    model: Model,
    events: Events,
    last_frame: Option<Instant>,
    pub resume: Option<String>,
}
async fn write(ws: &mut Ws, v: Value) -> Result<(), String> {
    timeout(
        Duration::from_secs(2),
        ws.send(Message::Text(v.to_string().into())),
    )
    .await
    .map_err(|_| "live write timeout")?
    .map_err(|_| "live write failed".into())
}
async fn read(ws: &mut Ws) -> Result<Value, String> {
    loop {
        let msg = ws
            .next()
            .await
            .ok_or("live connection ended")?
            .map_err(|_| "live read failed")?;
        if msg.is_close() {
            return Err("live connection closed".into());
        }
        if !(msg.is_text() || msg.is_binary()) {
            continue;
        }
        let v: Value =
            serde_json::from_slice(&msg.into_data()).map_err(|_| "invalid live packet")?;
        if !v["error"].is_null() || v["type"] == "error" || v["event_type"] == "error" {
            return Err("live provider rejected request".into());
        }
        return Ok(v);
    }
}
impl Session {
    pub async fn connect(model: &str, key: &str, resume: Option<&str>) -> Result<Self, String> {
        Self::connect_with(model, key, resume, Capabilities::default()).await
    }
    pub async fn connect_with(
        model: &str,
        key: &str,
        resume: Option<&str>,
        caps: Capabilities,
    ) -> Result<Self, String> {
        let m = Model::parse(model)?;
        if key.trim().is_empty() {
            return Err("missing live API key".into());
        }
        timeout(
            Duration::from_secs(15),
            Self::handshake(m, key, resume, m.endpoint(), caps),
        )
        .await
        .map_err(|_| "live handshake timeout")?
    }
    async fn handshake(
        model: Model,
        key: &str,
        resume: Option<&str>,
        endpoint: &str,
        caps: Capabilities,
    ) -> Result<Self, String> {
        let mut req = endpoint
            .into_client_request()
            .map_err(|_| "invalid endpoint")?;
        let (header, secret) = if model == Model::OpenAi {
            ("authorization", format!("Bearer {key}"))
        } else {
            ("x-goog-api-key", key.to_owned())
        };
        req.headers_mut()
            .insert(header, secret.parse().map_err(|_| "invalid credentials")?);
        let mut config = WebSocketConfig::default();
        config.max_message_size = Some(2 * 1024 * 1024);
        config.max_frame_size = config.max_message_size;
        let (mut ws, _) = connect_async_with_config(req, Some(config), true)
            .await
            .map_err(|_| "live connection failed")?;
        let setup = match model {
            Model::OpenAi => {
                if read(&mut ws).await?["type"] != "session.created" {
                    return Err("expected session.created".into());
                }
                openai_realtime::setup(caps)
            }
            Model::Gemini => gemini_live::setup(caps, resume),
            Model::GeminiV1 => gemini_duplex::setup_v1(caps),
            Model::Duplex => gemini_duplex::setup(caps),
        };
        write(&mut ws, setup).await?;
        loop {
            let v = read(&mut ws).await?;
            let ready = match model {
                Model::Gemini => v.get("setupComplete").is_some(),
                Model::GeminiV1 | Model::Duplex => matches!(
                    v["event_type"].as_str(),
                    Some("interaction.created" | "interaction.connected")
                ),
                Model::OpenAi => v["type"] == "session.updated",
            };
            if ready {
                break;
            }
        }
        Ok(Self {
            ws,
            model,
            events: Events {
                caps,
                ..Events::default()
            },
            last_frame: None,
            resume: None,
        })
    }
    #[cfg(test)]
    pub(super) async fn mock(model: Model, url: &str, caps: Capabilities) -> Result<Self, String> {
        Self::handshake(model, "unit-test", None, url, caps).await
    }
    pub async fn send(&mut self, command: Value) -> Result<(), String> {
        if command["op"] == "live_frame" {
            let min_gap = if self.model == Model::OpenAi {
                Duration::from_millis(400)
            } else {
                Duration::from_secs(1)
            };
            if self.last_frame.is_some_and(|t| t.elapsed() < min_gap) {
                return Ok(());
            }
            self.last_frame = Some(Instant::now());
        }
        let packets = match self.model {
            Model::Gemini => gemini_live::encode(&command),
            Model::GeminiV1 => gemini_duplex::encode_v1(&command),
            Model::Duplex => gemini_duplex::encode(&command),
            Model::OpenAi => openai_realtime::encode(&mut self.events, &command),
        };
        for packet in packets {
            write(&mut self.ws, packet).await?
        }
        Ok(())
    }
    pub async fn recv(&mut self) -> Result<Value, String> {
        loop {
            if let Some(item) = self.events.queue.pop_front() {
                return Ok(item);
            }
            let v = read(&mut self.ws).await?;
            match self.model {
                Model::Gemini => gemini_live::ingest(&mut self.events, &v, &mut self.resume),
                Model::GeminiV1 | Model::Duplex => gemini_duplex::ingest(&mut self.events, &v),
                Model::OpenAi => {
                    openai_realtime::ingest(&mut self.events, &v);
                    if self.events.response.is_none() && self.events.continue_after {
                        self.events.continue_after = false;
                        write(&mut self.ws, json!({"type":"response.create"})).await?;
                    }
                }
            }
        }
    }
}
