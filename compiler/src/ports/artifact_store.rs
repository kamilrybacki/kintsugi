use std::io;
use std::path::PathBuf;

use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::LockfileError;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error(transparent)]
    Lockfile(#[from] LockfileError),
    #[error("{}: {reason}", path.display())]
    Corrupt { path: PathBuf, reason: String },
}

/// Keeps frozen weights where `#[neural_fn]` finds them at the next build.
pub trait ArtifactStore: Send + Sync + 'static {
    /// Persists `weights` and records them, with their scores, as the frozen state of `spec`.
    fn save(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        eval_loss: f32,
        pass_rate: f32,
    ) -> Result<(), StoreError>;

    /// The weights frozen for exactly this spec, if there are any.
    fn load(&self, spec: &FunctionSpec) -> Result<Option<WeightArtifact>, StoreError>;
}
