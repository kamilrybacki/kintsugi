//! Training-side vocabulary. Plain data, no I/O.

pub(crate) mod certainty;
mod dataset;
#[cfg(feature = "online-tuning")]
pub(crate) mod decisions;
mod eval_report;
#[cfg(feature = "online-tuning")]
mod history;
mod labels;
mod layers;
mod lines;
mod locked;
mod lockfile;
mod loss;
pub(crate) mod measured;
mod mutation;
mod origins;
mod pieces;
mod progress;
mod replay;
mod rng;
mod sample;
mod sampler;
mod scale;
mod session;
mod task;
mod trees;

pub use certainty::SURE;
pub use dataset::{Dataset, EvalSuite, EvalSuiteError};
#[cfg(feature = "online-tuning")]
pub use decisions::{LogError, label_of, read_log};
pub use eval_report::{EvalFailure, EvalReport};
#[cfg(feature = "online-tuning")]
pub use history::{Current, History};
pub use labels::{Correction, LabelSet, LabelsError};
pub use layers::Layers;
pub use lines::{HOLDS, Lines, Straightened};
pub use locked::LockedError;
pub use lockfile::{LockEntry, Lockfile, LockfileError};
pub use loss::{loss, losses, sample_loss};
pub use measured::Measured;
pub use mutation::Mutation;
pub use nemalite::domain::{FeatureRow, feature_names};
pub(crate) use origins::Origins;
pub use pieces::Pieces;
pub use progress::{PROGRESS_HEADER, Progress};
pub use replay::ReplayBuffer;
pub use rng::Rng;
pub use sample::{EncodedSample, RawSample, SampleError, Source, Stake};
pub use sampler::InputSampler;
pub use scale::Scale;
pub use session::TrainingSession;
pub use task::{GoalError, LawError, Region, Task, TaskError};
pub use trees::{Cut, Gains, Manner, Orchard, Trees};

/// Spec shared by unit tests across the crate.
#[cfg(test)]
pub(crate) const SAMPLE_SPEC: nemalite::FunctionSpec = {
    use nemalite::domain::{Activation, Asked, Feature, FunctionSpec, Hidden, SpecHash};

    const INPUTS: &[Feature] = &[Feature::range("load", 0.0, 10.0), Feature::flag("idle")];
    const OUTPUTS: &[Feature] = &[Feature::flag("result")];

    FunctionSpec {
        hash: SpecHash::from_raw(1),
        name: "overloaded",
        module: "tests",
        behavior: "Is the machine overloaded?",
        inputs: INPUTS,
        outputs: OUTPUTS,
        activation: Activation::Sigmoid,
        asked: Asked::Values,
        hidden: Hidden::Neurons(8),
        sealed: false,
        crate_root: "/nonexistent",
    }
};
