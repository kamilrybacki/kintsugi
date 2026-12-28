//! Use cases, written against the ports only.

mod balancing;
mod building;
mod compilation;
mod growing;
#[cfg(feature = "online-tuning")]
mod live_growth;
#[cfg(feature = "online-tuning")]
mod online_tuning;

pub use balancing::Mistakes;
pub use building::{BuildConfig, BuildError, Builder, Built, Shortcomings};
pub use compilation::{CompilationConfig, CompilationOutcome, CompilationService, CompileError};
pub use growing::{Critic, Generation, Grower, Grown, Growth, GrowthConfig};
#[cfg(feature = "online-tuning")]
pub use live_growth::{LiveGrowth, Takeover};
#[cfg(feature = "online-tuning")]
pub use online_tuning::{OnlineTuningConfig, OnlineTuningService};
