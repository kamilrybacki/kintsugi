//! What the services need from the outside world.

mod artifact_store;
mod eval_runner;
mod model_trainer;
mod teacher;

pub use artifact_store::{ArtifactStore, StoreError};
pub use eval_runner::EvalRunner;
pub use model_trainer::{ModelTrainer, TrainError};
pub use teacher::{TeacherError, TeacherProvider};
