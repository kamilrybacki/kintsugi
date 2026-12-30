//! The vocabulary shared by the runtime and the compiler. Plain data, no I/O.

mod artifact;
mod eval_case;
mod feature;
pub mod goal;
mod hash;
pub mod law;
mod row;
mod spec;
mod stats;

pub use artifact::{Activation, MAX_HIDDEN_LAYERS, PIECE, Shape, WeightArtifact};
pub use eval_case::{EvalCase, EvalSuiteFn, RawCase};
pub use feature::{Feature, FeatureKind, feature_names};
pub use goal::{Goal, GoalFn, RawGoal};
pub(crate) use hash::Fnv1a;
pub use hash::SpecHash;
pub use law::{Condition, Law, LawFn, RawLaw};
pub use row::FeatureRow;
pub use spec::{Asked, FunctionSpec, Hidden, schema_fingerprint};
pub use stats::TrainingStats;
