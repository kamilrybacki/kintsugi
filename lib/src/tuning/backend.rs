use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::domain::{FunctionSpec, RawCase, WeightArtifact};

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// What a backend needs to know to tune one function.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningTask {
    pub spec: FunctionSpec,
    /// Held-out cases to judge the network by; not to be trained on.
    pub eval_suite: Vec<RawCase>,
}

/// Weights together with the scores measured for exactly these weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub weights: WeightArtifact,
    pub eval_loss: f32,
    pub pass_rate: f32,
    pub latency: Duration,
    /// Live inputs learned from so far.
    pub samples: u64,
}

/// Learns one function. Lives on that function's worker thread, so it may block.
pub trait Learner: Send {
    /// Learns from live inputs, given in natural units, and returns the improved network.
    fn learn(&mut self, inputs: &[Vec<f32>]) -> Result<Checkpoint, BoxError>;
}

/// Trains and persists networks on behalf of shadow mode.
pub trait TuningBackend: Send + Sync + 'static {
    /// Prepares learning and evaluates the network it starts from.
    fn start(&self, task: TuningTask) -> Result<(Checkpoint, Box<dyn Learner>), BoxError>;

    /// Stores a checkpoint where `#[neural_fn]` finds it at the next build.
    fn persist(&self, spec: &FunctionSpec, checkpoint: &Checkpoint) -> Result<(), BoxError>;
}

static INSTALLED: OnceLock<Arc<dyn TuningBackend>> = OnceLock::new();

/// Installs the backend used by all neural functions of this process. Call it once at startup.
pub fn install(backend: impl TuningBackend) -> Result<(), AlreadyInstalled> {
    INSTALLED
        .set(Arc::new(backend))
        .map_err(|_| AlreadyInstalled)
}

pub(super) fn installed() -> Option<Arc<dyn TuningBackend>> {
    INSTALLED.get().cloned()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlreadyInstalled;

impl fmt::Display for AlreadyInstalled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a tuning backend is already installed")
    }
}

impl std::error::Error for AlreadyInstalled {}
