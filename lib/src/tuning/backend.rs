use std::fmt;
use std::sync::{Arc, OnceLock};

use super::FreezeError;
use crate::domain::{FunctionSpec, RawCase, RawGoal, RawLaw, WeightArtifact};
pub use crate::feedback::BoxError;
use crate::feedback::Report;

/// What a backend needs to know to tune one function.
#[derive(Clone, Debug, PartialEq)]
pub struct TuningTask {
    /// What the function is for.
    pub spec: FunctionSpec,
    /// Held-out cases to judge the network by; not to be trained on.
    pub eval_suite: Vec<RawCase>,
    /// What has to be proven before weights can be frozen.
    pub laws: Vec<RawLaw>,
    /// What to optimize for, and which limits to keep.
    pub goals: Vec<RawGoal>,
}

/// Weights together with the scores measured for exactly these weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    /// The network as it is now.
    pub weights: WeightArtifact,
    /// Its loss on the eval cases. Smaller is better.
    pub eval_loss: f32,
    /// Share of the eval cases that it gets right.
    pub pass_rate: f32,
    /// Share of recent live inputs answered like the teacher, before learning from them.
    pub agreement: Option<f32>,
    /// Live inputs learned from so far.
    pub samples: u64,
    /// Weights that are better than the ones frozen before. From now on they answer calls of the
    /// plain function. `None` leaves everything as it is.
    pub frozen: Option<WeightArtifact>,
}

/// Learns one function. Lives on that function's worker thread, so it may block.
pub trait Learner: Send {
    /// Learns from live inputs, given in natural units, and returns the improved network.
    fn learn(&mut self, inputs: &[Vec<f32>]) -> Result<Checkpoint, BoxError>;

    /// Learns from what became of decisions, and returns the improved network.
    fn hear(&mut self, _reports: &[Report]) -> Result<Checkpoint, BoxError> {
        Err("this backend doesn't learn from feedback".into())
    }
}

/// Does the learning and freezing on behalf of shadow mode.
pub trait TuningBackend: Send + Sync + 'static {
    /// Prepares learning and evaluates the network it starts from.
    fn start(&self, task: TuningTask) -> Result<(Checkpoint, Box<dyn Learner>), BoxError>;

    /// Trains the weights to ship from everything labelled so far, checks them against the eval
    /// suite and the laws, and stores them where `#[nematic_fn]` finds them at the next build.
    ///
    /// The result depends on the labels only, not on the order or the pace in which they arrived.
    fn freeze(&self, task: &TuningTask) -> Result<WeightArtifact, FreezeError>;
}

static INSTALLED: OnceLock<Arc<dyn TuningBackend>> = OnceLock::new();

/// Installs the backend used by all nematic functions of this process. Call it once at startup.
pub fn install(backend: impl TuningBackend) -> Result<(), AlreadyInstalled> {
    INSTALLED
        .set(Arc::new(backend))
        .map_err(|_| AlreadyInstalled)
}

pub(super) fn installed() -> Option<Arc<dyn TuningBackend>> {
    INSTALLED.get().cloned()
}

/// A process has one backend, and this one has it already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlreadyInstalled;

impl fmt::Display for AlreadyInstalled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a tuning backend is already installed")
    }
}

impl std::error::Error for AlreadyInstalled {}
