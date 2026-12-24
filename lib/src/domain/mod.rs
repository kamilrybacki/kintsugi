//! The vocabulary shared by the runtime and the compiler. Plain data, no I/O.

mod acceptance;
mod artifact;
mod eval_case;
mod feature;
mod hash;
mod spec;
mod stats;

pub use acceptance::Acceptance;
pub use artifact::{Activation, Shape, WeightArtifact};
pub use eval_case::{EvalCase, EvalSuiteFn, RawCase};
pub use feature::{Feature, FeatureKind};
pub(crate) use hash::Fnv1a;
pub use hash::SpecHash;
pub use spec::{FunctionSpec, schema_fingerprint};
pub use stats::TrainingStats;
