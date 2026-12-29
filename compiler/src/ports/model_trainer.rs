use nemalite::domain::Shape;
use nemalite::{FunctionSpec, WeightArtifact};

use crate::domain::{EncodedSample, LockedError, Rng, TrainingSession};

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
    /// What the key of a sealed function adds to the seed, or nobody would need it to make the same weights
    /// from the same labels. 0 for functions that aren't sealed.
    fn secret(&self, spec: &FunctionSpec) -> Result<u64, LockedError>;

    /// Fresh, untrained weights in the shape `spec` asks for.
    fn initialize(&self, spec: &FunctionSpec, rng: &mut Rng) -> WeightArtifact {
        self.initialize_in(spec, spec.shape(), rng)
    }

    /// Fresh, untrained weights in any shape.
    fn initialize_in(&self, spec: &FunctionSpec, shape: Shape, rng: &mut Rng) -> WeightArtifact;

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

    /// A fixed number of updates in steps that get smaller towards the end. What a network is worth
    /// afterwards depends on the network and not on the last few samples it happened to see.
    fn practise(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
        updates: usize,
    ) -> Result<(), TrainError>;

    /// The same in a way that depends on the task.
    fn practise_like(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
        practice: Practice,
    ) -> Result<(), TrainError>;
}

/// How a network practises.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Practice {
    pub updates: usize,
    pub learning_rate: f32,
    /// How strongly it prefers small weights. It counts like this many more labels.
    pub modesty: f32,
    /// How strongly its first neurons prefer to look at few inputs, in the same measure. Without it, they
    /// look at all of them a little, also at those that don't matter.
    pub focus: f32,
}
