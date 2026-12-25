use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::{EvalReport, EvalSuite};

/// Judges weights against an eval suite, using the same inference code that ships to production.
pub trait EvalRunner: Send + Sync + 'static {
    /// Runs every case and says which ones fail.
    fn evaluate(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        suite: &EvalSuite,
    ) -> EvalReport;
}
