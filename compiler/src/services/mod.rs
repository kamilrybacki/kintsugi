//! Use cases, written against the ports only.

mod building;
mod compilation;
mod growing;
#[cfg(feature = "online-tuning")]
mod live_growth;
#[cfg(feature = "online-tuning")]
mod online_tuning;

pub use building::{BuildConfig, BuildError, Builder, Shortcomings};
pub use compilation::{CompilationConfig, CompilationOutcome, CompilationService, CompileError};
pub use growing::{Critic, Generation, Grower, Grown, Growth, GrowthConfig};
#[cfg(feature = "online-tuning")]
pub use live_growth::{LiveGrowth, Takeover};
#[cfg(feature = "online-tuning")]
pub use online_tuning::{OnlineTuningConfig, OnlineTuningService};
