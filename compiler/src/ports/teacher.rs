use std::future::Future;

use kintsugi::FunctionSpec;

use crate::domain::{Dataset, EvalFailure};

/// Whatever kept a teacher from answering: network, quota, unparsable output.
#[derive(Debug, thiserror::Error)]
#[error("teacher failed: {0}")]
pub struct TeacherError(#[source] pub Box<dyn std::error::Error + Send + Sync>);

impl TeacherError {
    /// Wraps any error, or a text.
    pub fn new(cause: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Self {
        Self(cause.into())
    }
}

/// Source of labelled examples, typically a large language model reading
/// [`FunctionSpec::behavior`].
///
/// Implementations can write plain `async fn`s. In shadow mode they are driven by a simple
/// `block_on` on a dedicated thread, so a client that needs a specific runtime (e.g. Tokio) has to
/// bring it along.
///
/// Everything returned is validated against the spec's schema before it is trained on.
pub trait TeacherProvider: Send + Sync + 'static {
    /// Invents about `count` diverse labelled examples from the spec alone.
    fn synthesize_dataset(
        &self,
        spec: &FunctionSpec,
        count: usize,
    ) -> impl Future<Output = Result<Dataset, TeacherError>> + Send;

    /// Produces about `count` examples in the neighborhood of what the network got wrong.
    ///
    /// The failing cases themselves should not be returned: they are the held-out eval suite.
    fn refine_on_failures(
        &self,
        spec: &FunctionSpec,
        failures: &[EvalFailure],
        count: usize,
    ) -> impl Future<Output = Result<Dataset, TeacherError>> + Send;

    /// Labels live inputs observed in shadow mode, given in natural units.
    fn label(
        &self,
        spec: &FunctionSpec,
        inputs: &[Vec<f32>],
    ) -> impl Future<Output = Result<Dataset, TeacherError>> + Send;
}
