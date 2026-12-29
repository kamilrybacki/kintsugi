use std::io;
use std::path::PathBuf;

#[cfg(feature = "online-tuning")]
use nemalite::feedback::Report;
use nemalite::{FunctionSpec, WeightArtifact};

use crate::domain::{LabelSet, LabelsError, LockedError, LockfileError, Measured, Progress};

/// Why weights or labels could not be read or written.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("{}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
    #[error(transparent)]
    Lockfile(#[from] LockfileError),
    #[error("{}: {source}", path.display())]
    Labels { path: PathBuf, source: LabelsError },
    #[error("{}: {reason}", path.display())]
    Corrupt { path: PathBuf, reason: String },
    #[error("{}: {source}", path.display())]
    Locked { path: PathBuf, source: LockedError },
    #[cfg(feature = "online-tuning")]
    #[error("{}: {source}", path.display())]
    Decisions {
        path: PathBuf,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("the proof isn't kept, because it contains the weights and the function is sealed")]
    TellingProof,
}

/// What frozen weights are based on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Provenance {
    pub labels: usize,
    pub eval_cases: usize,
    pub laws: usize,
}

/// Keeps frozen weights where `#[nematic_fn]` finds them at the next build, and labels where people
/// can review them.
pub trait ArtifactStore: Send + Sync + 'static {
    /// Persists `weights` and records them as the frozen state of `spec`.
    fn save(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        provenance: Provenance,
    ) -> Result<(), StoreError>;

    /// Keeps what became of the goals next to the weights that were saved last, for people to compare.
    fn note_goals(&self, _spec: &FunctionSpec, _goals: &[Measured]) -> Result<(), StoreError> {
        Ok(())
    }

    /// The weights frozen for exactly this spec, if there are any.
    fn load(&self, spec: &FunctionSpec) -> Result<Option<WeightArtifact>, StoreError>;

    /// Keeps the labels of this spec in place of those that were there.
    fn save_labels(&self, spec: &FunctionSpec, labels: &LabelSet) -> Result<(), StoreError>;

    /// The labels recorded for this spec; empty if there are none.
    fn load_labels(&self, spec: &FunctionSpec) -> Result<LabelSet, StoreError>;

    /// Remembers what somebody has said about a decision, so that a program can go on learning after a
    /// restart.
    #[cfg(feature = "online-tuning")]
    fn remember(&self, _spec: &FunctionSpec, _report: &Report) -> Result<(), StoreError> {
        Ok(())
    }

    /// The newest `count` of those reports, oldest first. Older ones may be gone for good afterwards.
    #[cfg(feature = "online-tuning")]
    fn recall(&self, _spec: &FunctionSpec, _count: usize) -> Result<Vec<Report>, StoreError> {
        Ok(Vec::new())
    }

    /// Notes how shadow mode is going, for `cargo nemalite watch`. With `restart`, everything noted
    /// before is forgotten.
    fn note_progress(
        &self,
        spec: &FunctionSpec,
        progress: &Progress,
        restart: bool,
    ) -> Result<(), StoreError>;
}
