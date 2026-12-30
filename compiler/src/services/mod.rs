//! Use cases, written against the ports only.

mod balancing;
mod building;
mod compilation;
mod examining;
#[cfg(feature = "online-tuning")]
mod forgetting;
mod growing;
mod learning;
#[cfg(feature = "online-tuning")]
mod live_growth;
mod masters;
#[cfg(feature = "online-tuning")]
mod online_tuning;
#[cfg(feature = "online-tuning")]
mod settling;
mod weighing;

pub use balancing::Mistakes;
pub use building::{BuildConfig, BuildError, Builder, Built, Shortcomings};
pub use compilation::{CompilationConfig, CompilationOutcome, CompilationService, CompileError};
pub use examining::{Exam, ExamError, examine};
pub use growing::{Critic, Generation, Grower, Grown, Growth, GrowthConfig};
pub use learning::Habits;
#[cfg(feature = "online-tuning")]
pub use live_growth::{LiveGrowth, Takeover};
#[cfg(feature = "online-tuning")]
pub use online_tuning::{OnlineTuningConfig, OnlineTuningService};
#[cfg(feature = "online-tuning")]
pub use settling::{ENOUGH_TRIED, Settled, pool, settle};
pub use weighing::Attention;
