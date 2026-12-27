//! Training-side vocabulary. Plain data, no I/O.

mod dataset;
mod eval_report;
mod history;
mod labels;
mod lockfile;
mod loss;
mod progress;
mod replay;
mod rng;
mod sample;
mod sampler;
mod session;
mod task;

pub use dataset::{Dataset, EvalSuite, EvalSuiteError};
pub use eval_report::{EvalFailure, EvalReport};
pub use history::History;
pub use labels::{LabelSet, LabelsError};
pub use lockfile::{LockEntry, Lockfile, LockfileError};
pub use loss::{loss, loss_gradient};
pub use progress::{PROGRESS_HEADER, Progress};
pub use replay::ReplayBuffer;
pub use rng::Rng;
pub use sample::{EncodedSample, FeatureRow, RawSample, SampleError, feature_names};
pub use sampler::InputSampler;
pub use session::TrainingSession;
pub use task::{LawError, Region, Task, TaskError};

/// Spec shared by unit tests across the crate.
#[cfg(test)]
pub(crate) const SAMPLE_SPEC: kintsugi::FunctionSpec = {
    use kintsugi::domain::{Activation, Feature, FunctionSpec, Hidden, SpecHash};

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
        hidden: Hidden::Neurons(8),
        crate_root: "/nonexistent",
    }
};
