//! Runtime for functions that are specified in natural language and executed as micro neural
//! networks.
//!
//! ```ignore
//! #[neural_fn(
//!     behavior = "Determines whether a support ticket is an urgent infrastructure outage.",
//!     acceptance = "Pass rate >= 0.98, latency < 100us",
//!     eval_suite = [test_outages, test_billing]
//! )]
//! fn is_urgent(input: TicketFeatures) -> bool;
//! ```
//!
//! By default `is_urgent(ticket)` is a plain forward pass over weights that are baked into the
//! binary. With the `online-tuning` feature, `is_urgent::unfreeze()` and `is_urgent::freeze()`
//! appear next to it; see the `tuning` module.

pub mod domain;
pub mod encoding;
pub mod inference;
#[doc(hidden)]
pub mod macro_support;
#[cfg(feature = "online-tuning")]
pub mod tuning;

pub use domain::{Acceptance, EvalCase, Feature, FunctionSpec, SpecHash, WeightArtifact};
pub use encoding::{FeatureDecode, FeatureEncode};
pub use macros::neural_fn;
