pub mod auth;
pub mod live;
pub mod mcp;
pub mod mock;
pub mod openai_compat;
pub mod provider;
pub mod realtime;

pub use auth::*;
pub use mcp::*;
pub use mock::*;
pub use openai_compat::*;
pub use provider::*;
pub use realtime::*;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("invalid provider specification: {0}")]
    InvalidSpec(String),

    #[error("authentication error: {0}")]
    Auth(String),

    #[error("connection failed: {0}")]
    Connect(&'static str),

    #[error("HTTP provider error: {0}")]
    Http(String),

    #[error("upstream HTTP {status}: {body}")]
    Server { status: u16, body: String },

    #[error("WebSocket error: {0}")]
    WebSocket(String),

    #[error("protocol error: {0}")]
    Protocol(#[from] skydive_protocol::ProtocolError),

    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("unsupported operation: {0}")]
    Unsupported(String),

    #[error("invalid session state: {0}")]
    InvalidState(String),
}

pub fn crate_name() -> &'static str {
    "skydive-providers"
}
