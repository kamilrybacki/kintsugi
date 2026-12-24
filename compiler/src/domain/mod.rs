//! Training-side vocabulary. Plain data, no I/O.

mod dataset;
mod eval_report;
mod lockfile;
mod loss;
mod replay;
mod rng;
mod sample;
mod sampler;
mod session;

pub use dataset::{Dataset, EvalSuite, EvalSuiteError};
pub use eval_report::{EvalFailure, EvalReport};
pub use lockfile::{LockEntry, Lockfile, LockfileError};
pub use loss::{loss, loss_gradient};
pub use replay::ReplayBuffer;
pub use rng::Rng;
pub use sample::{EncodedSample, FeatureRow, RawSample, SampleError};
pub use sampler::InputSampler;
pub use session::TrainingSession;

/// Spec shared by unit tests across the crate.
#[cfg(test)]
pub(crate) const SAMPLE_SPEC: kintsugi::FunctionSpec = {
    use kintsugi::domain::{Acceptance, Activation, Feature, FunctionSpec, SpecHash};

    const INPUTS: &[Feature] = &[Feature::range("load", 0.0, 10.0), Feature::flag("idle")];
    const OUTPUTS: &[Feature] = &[Feature::flag("result")];

    FunctionSpec {
        hash: SpecHash::from_raw(1),
        name: "overloaded",
        module: "tests",
        behavior: "Is the machine overloaded?",
        acceptance: Acceptance::new(1.0, None),
        inputs: INPUTS,
        outputs: OUTPUTS,
        activation: Activation::Sigmoid,
        hidden: 8,
        crate_root: "/nonexistent",
    }
};
