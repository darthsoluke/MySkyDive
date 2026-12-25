//! Persistent simulation transports. No desktop events or implicit action authority.
mod capabilities;
mod gemini_duplex;
mod gemini_live;
mod openai_realtime;
mod protocol;
mod transport;
pub use capabilities::{valid_duplex_tool, valid_physical, Capabilities, DUPLEX_TOOLS, PHYSICAL, TOOLS};
pub use transport::Session;
#[cfg(test)]
mod tests;
