use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::{EncodedSample, Rng, TrainingSession};

/// Why a training gave nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum TrainError {
    #[error("there is nothing to train on")]
    NoData,
    #[error("training diverged: the loss or a gradient is no longer finite")]
    Diverged,
}

/// Fits network weights to samples.
///
/// On error the session keeps the last good weights.
pub trait ModelTrainer: Send + Sync + 'static {
    /// Fresh, untrained weights in the shape `spec` asks for.
    fn initialize(&self, spec: &FunctionSpec, rng: &mut Rng) -> WeightArtifact;

    /// Trains until converged or out of budget and returns the final training loss.
    fn fit(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
    ) -> Result<f32, TrainError>;

    /// A small, bounded amount of training for shadow mode. Returns the training loss.
    fn step(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
    ) -> Result<f32, TrainError>;
}
