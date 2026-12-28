//! Runtime for functions that are specified in natural language and executed as micro neural
//! networks.
//!
//! ```ignore
//! #[nematic_fn(
//!     behavior = "Determines whether a support ticket is an urgent infrastructure outage.",
//!     eval_suite = [test_outages, test_billing],
//!     always = [never_for_billing],
//! )]
//! fn is_urgent(input: TicketFeatures) -> bool;
//! ```
//!
//! By default `is_urgent(ticket)` is a plain forward pass over weights that are baked into the
//! binary. With the `online-tuning` feature, `is_urgent::unfreeze()` and `is_urgent::freeze()`
//! appear next to it; see the `tuning` module. With the `feedback` feature there is
//! `is_urgent::decide(ticket)`, whose answer can be told later how it went; see the `feedback` module.

#![warn(missing_docs)]

pub mod domain;
pub mod encoding;
#[cfg(feature = "feedback")]
pub mod feedback;
pub mod inference;
#[doc(hidden)]
pub mod macro_support;
#[cfg(feature = "sealed")]
pub mod sealed;
#[cfg(feature = "online-tuning")]
pub mod tuning;

pub use domain::{EvalCase, Feature, FunctionSpec, SpecHash, WeightArtifact};
pub use domain::{goal, law};
pub use encoding::{FeatureDecode, FeatureEncode};
pub use macros::{Features, nematic_fn};
