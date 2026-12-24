//! The forward pass and the weight format. Pure `core`-style Rust: no dependencies, no `unsafe`,
//! no allocation while inferring.

mod format;
mod mlp;

pub use format::{FormatError, HEADER_LEN, Header};
pub use mlp::{Mlp, dot};
