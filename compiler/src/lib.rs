//! Turns a behavioral spec plus an eval suite into trained weights.
//!
//! `services` orchestrate, `ports` say what they need from the outside, `adapters` provide it.
//!
//! This crate is a development tool. Production binaries only depend on `nemalite`.

pub mod adapters;
#[cfg(feature = "cli")]
pub mod cli;
pub mod domain;
pub mod ports;
pub mod services;

/// Enables shadow mode for all nematic functions of this process, learning from `teacher` and
/// freezing to the crate that declares the function. Call it once at startup.
#[cfg(feature = "online-tuning")]
pub fn install(
    teacher: impl ports::TeacherProvider,
) -> Result<(), nemalite::tuning::AlreadyInstalled> {
    install_with(teacher, services::OnlineTuningConfig::default())
}

/// Like [`install`], with settings of your own.
///
/// To replace the trainer, evaluator, prover or store, assemble a
/// [`services::OnlineTuningService`] and pass it to [`nemalite::tuning::install`].
#[cfg(feature = "online-tuning")]
pub fn install_with(
    teacher: impl ports::TeacherProvider,
    config: services::OnlineTuningConfig,
) -> Result<(), nemalite::tuning::AlreadyInstalled> {
    use adapters::{BoundProver, FsArtifactStore, LocalEvalRunner, SimpleMlpTrainer};

    nemalite::tuning::install(services::OnlineTuningService::new(
        teacher,
        SimpleMlpTrainer::default(),
        LocalEvalRunner::default(),
        BoundProver::default(),
        FsArtifactStore::new(),
        config,
    ))
}
