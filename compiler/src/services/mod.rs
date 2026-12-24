//! Use cases, written against the ports only.

mod building;
mod compilation;
#[cfg(feature = "online-tuning")]
mod online_tuning;

pub use building::{BuildConfig, BuildError, Builder, Shortcomings};
pub use compilation::{CompilationConfig, CompilationOutcome, CompilationService, CompileError};
#[cfg(feature = "online-tuning")]
pub use online_tuning::{OnlineTuningConfig, OnlineTuningService};
