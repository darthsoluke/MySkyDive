use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("event payload exceeds {limit} bytes (got {actual})")]
    EventTooLarge { actual: usize, limit: usize },

    #[error("invalid frame dimensions: {width}x{height} ({reason})")]
    InvalidFrameDimensions {
        width: u32,
        height: u32,
        reason: String,
    },

    #[error("unsupported platform: {0} (supported: macos, windows)")]
    UnsupportedPlatform(String),

    #[error("invalid command syntax: {0}")]
    InvalidCommand(String),

    #[error("invalid coordinate or out-of-range parameter: {0}")]
    InvalidParameter(String),

    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("missing required field: {0}")]
    MissingField(String),
}
