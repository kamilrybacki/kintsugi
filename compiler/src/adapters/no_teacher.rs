use nemalite::FunctionSpec;

use crate::domain::{Dataset, EvalFailure};
use crate::ports::{TeacherError, TeacherProvider};

/// For functions that only learn from what becomes of their decisions. It has an answer to nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoTeacher;

impl TeacherProvider for NoTeacher {
    async fn synthesize_dataset(
        &self,
        spec: &FunctionSpec,
        _: usize,
    ) -> Result<Dataset, TeacherError> {
        Err(nobody(spec))
    }

    async fn refine_on_failures(
        &self,
        spec: &FunctionSpec,
        _: &[EvalFailure],
        _: usize,
    ) -> Result<Dataset, TeacherError> {
        Err(nobody(spec))
    }

    /// Nothing, which is not an error: there may be feedback later.
    async fn label(&self, _: &FunctionSpec, _: &[Vec<f32>]) -> Result<Dataset, TeacherError> {
        Ok(Dataset::default())
    }
}

fn nobody(spec: &FunctionSpec) -> TeacherError {
    TeacherError::new(format!(
        "`{}` has no teacher that could make labels up, only feedback",
        spec.name
    ))
}
