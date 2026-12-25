use kintsugi::domain::RawLaw;
use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::Region;

/// Whether a law holds for a network.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    /// It holds for every input it applies to.
    Proven,
    /// It does not hold for this input, given in natural units.
    Broken { input: Vec<f32> },
    /// No proof and no counterexample within budget. The network is indecisive around this input.
    Undecided { input: Vec<f32> },
    /// A second opinion was asked for and did not confirm the proof.
    Rejected { reason: String },
}

/// Decides laws for all inputs at once instead of trying some.
pub trait LawProver: Send + Sync + 'static {
    /// Decides `law` for these weights. `region` has all inputs that the law is about.
    fn prove(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        law: &RawLaw,
        region: &Region,
    ) -> Verdict;
}
