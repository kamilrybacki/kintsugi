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

/// Lets all nematic functions of this process learn from what becomes of their decisions, and remember
/// it in this folder. Call it once at startup. That's all it takes.
///
/// `f::decide(input)` answers, and the function learns once the decision is told how it went. It
/// doesn't need a teacher or any weights to begin with, and after a restart it goes on where it was.
/// New weights only answer if they pass every eval case and every law is proven for them.
///
/// The folder belongs to one running program at a time. It contains live inputs.
#[cfg(feature = "online-tuning")]
pub fn learn_in(
    folder: impl Into<std::path::PathBuf>,
) -> Result<(), nemalite::tuning::AlreadyInstalled> {
    let config = services::OnlineTuningConfig::self_learning();
    install_in(folder, adapters::NoTeacher, config)
}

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
    install_store(adapters::FsArtifactStore::new(), teacher, config)
}

/// Like [`install_with`], but everything is kept in this folder and not next to the source code. For
/// programs that learn where there is none.
#[cfg(feature = "online-tuning")]
pub fn install_in(
    folder: impl Into<std::path::PathBuf>,
    teacher: impl ports::TeacherProvider,
    config: services::OnlineTuningConfig,
) -> Result<(), nemalite::tuning::AlreadyInstalled> {
    install_store(
        adapters::FsArtifactStore::rooted_at(folder),
        teacher,
        config,
    )
}

#[cfg(feature = "online-tuning")]
fn install_store(
    store: adapters::FsArtifactStore,
    teacher: impl ports::TeacherProvider,
    config: services::OnlineTuningConfig,
) -> Result<(), nemalite::tuning::AlreadyInstalled> {
    use adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};

    nemalite::tuning::install(services::OnlineTuningService::new(
        teacher,
        SimpleMlpTrainer::default(),
        LocalEvalRunner::default(),
        BoundProver::default(),
        store,
        config,
    ))
}
