//! The forward pass and the weight format. Pure `core`-style Rust: no dependencies, no `unsafe`,
//! no allocation while inferring.

mod format;
mod math;
mod mlp;
mod packed;

#[cfg(feature = "sealed")]
pub(crate) use format::SEALED_MAGIC;
pub use format::{FormatError, HEADER_LEN, Header};
pub use math::{exp, exp_eight, ln, ln_1p, sigmoid, sigmoids};
pub use mlp::{Mlp, dot};
pub use packed::{Packed, pack};
