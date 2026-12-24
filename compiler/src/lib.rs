//! Turns a behavioral spec plus an eval suite into trained weights.
//!
//! `services` orchestrate, `ports` say what they need from the outside, `adapters` provide it.
//!
//! This crate is a development tool. Production binaries only depend on `kintsugi`.

pub mod adapters;
pub mod domain;
pub mod ports;
pub mod services;

/// Enables shadow mode for all neural functions of this process, learning from `teacher` and
/// freezing to the crate that declares the function. Call it once at startup.
///
/// To replace the trainer, evaluator or store, assemble a [`services::OnlineTuningService`] and
/// pass it to [`kintsugi::tuning::install`].
#[cfg(feature = "online-tuning")]
pub fn install(
    teacher: impl ports::TeacherProvider,
) -> Result<(), kintsugi::tuning::AlreadyInstalled> {
    use adapters::{FsArtifactStore, LocalEvalRunner, SimpleMlpTrainer};
    use services::{OnlineTuningConfig, OnlineTuningService};

    kintsugi::tuning::install(OnlineTuningService::new(
        teacher,
        SimpleMlpTrainer::default(),
        LocalEvalRunner::default(),
        FsArtifactStore::new(),
        OnlineTuningConfig::default(),
    ))
}
