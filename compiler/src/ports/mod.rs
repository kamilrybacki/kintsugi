//! What the services need from the outside world.

mod artifact_store;
mod eval_runner;
mod law_prover;
mod model_trainer;
mod teacher;

pub use artifact_store::{ArtifactStore, Provenance, StoreError};
pub use eval_runner::EvalRunner;
pub use law_prover::{LawProver, Verdict};
pub use model_trainer::{ModelTrainer, Practice, TrainError};
pub use teacher::{TeacherError, TeacherProvider};
