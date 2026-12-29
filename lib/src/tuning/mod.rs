//! Shadow mode: answer from the current network, learn from every input in the background.
//!
//! Only compiled with the `online-tuning` feature. This module knows nothing about teachers or
//! training; a [`TuningBackend`] installed at startup does that part.

mod backend;
mod engine;
mod ready;
mod tuned;

pub use backend::{
    AlreadyInstalled, BoxError, Checkpoint, Learner, TuningBackend, TuningTask, install,
};
pub use engine::Dispatch;
pub use tuned::{FreezeError, Tuned, TunedOutput};
