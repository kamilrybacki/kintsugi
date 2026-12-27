use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::thread;

use arc_swap::{ArcSwap, ArcSwapOption, Guard};

use super::FreezeError;
use super::backend::{BoxError, Checkpoint, Learner, TuningBackend, TuningTask};
use crate::domain::{TrainingStats, WeightArtifact};

/// Inputs waiting for the worker. Beyond that they are dropped, not waited for.
const QUEUE_CAPACITY: usize = 1024;
/// Most inputs handed to the learner at once.
const MAX_BATCH: usize = 32;

/// What became of an input after it was answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// The background worker will learn from it.
    Queued,
    /// The worker cannot keep up; the input was dropped.
    QueueFull,
    /// The worker has died, i.e. the backend panicked; nothing is learned anymore.
    WorkerGone,
}

/// The current network of one function and the thread that keeps improving it.
pub(super) struct Engine {
    backend: Arc<dyn TuningBackend>,
    progress: Arc<Progress>,
    queue: SyncSender<Vec<f32>>,
    dropped: AtomicU64,
}

/// Written by the worker, read by callers, never locked.
struct Progress {
    checkpoint: ArcSwap<Checkpoint>,
    /// The weights frozen last by this process, by hand or by the learner.
    frozen: ArcSwapOption<WeightArtifact>,
    errors: AtomicU64,
    last_error: ArcSwapOption<String>,
}

impl Engine {
    pub(super) fn start(
        backend: Arc<dyn TuningBackend>,
        task: TuningTask,
    ) -> Result<Self, BoxError> {
        let name = format!("kintsugi:{}", task.spec.name);
        let (mut checkpoint, learner) = backend.start(task)?;
        let frozen = checkpoint.frozen.take().map(Arc::new);
        let progress = Arc::new(Progress {
            checkpoint: ArcSwap::from_pointee(checkpoint),
            frozen: ArcSwapOption::new(frozen),
            errors: AtomicU64::new(0),
            last_error: ArcSwapOption::empty(),
        });
        let (queue, inputs) = sync_channel(QUEUE_CAPACITY);
        let worker_progress = Arc::clone(&progress);
        // The worker ends when the engine, and with it the sending half, is dropped.
        thread::Builder::new()
            .name(name)
            .spawn(move || run_worker(learner, &inputs, &worker_progress))?;
        Ok(Self {
            backend,
            progress,
            queue,
            dropped: AtomicU64::new(0),
        })
    }

    /// The latest weights with their scores, as one consistent unit.
    pub(super) fn checkpoint(&self) -> Guard<Arc<Checkpoint>> {
        self.progress.checkpoint.load()
    }

    pub(super) fn frozen(&self) -> Guard<Option<Arc<WeightArtifact>>> {
        self.progress.frozen.load()
    }

    pub(super) fn freeze(&self, task: &TuningTask) -> Result<(), FreezeError> {
        let weights = self.backend.freeze(task)?;
        self.progress.frozen.store(Some(Arc::new(weights)));
        Ok(())
    }

    /// Hands an input to the worker without ever waiting for it.
    pub(super) fn dispatch(&self, input: Vec<f32>) -> Dispatch {
        let outcome = match self.queue.try_send(input) {
            Ok(()) => return Dispatch::Queued,
            Err(TrySendError::Full(_)) => Dispatch::QueueFull,
            Err(TrySendError::Disconnected(_)) => Dispatch::WorkerGone,
        };
        self.dropped.fetch_add(1, Ordering::Relaxed);
        outcome
    }

    pub(super) fn stats(&self, checkpoint: &Checkpoint) -> TrainingStats {
        TrainingStats {
            shape: checkpoint.weights.shape,
            eval_loss: checkpoint.eval_loss,
            pass_rate: checkpoint.pass_rate,
            agreement: checkpoint.agreement,
            samples: checkpoint.samples,
            dropped: self.dropped.load(Ordering::Relaxed),
            errors: self.progress.errors.load(Ordering::Relaxed),
        }
    }

    pub(super) fn last_error(&self) -> Option<Arc<String>> {
        self.progress.last_error.load_full()
    }
}

fn run_worker(mut learner: Box<dyn Learner>, inputs: &Receiver<Vec<f32>>, progress: &Progress) {
    while let Ok(first) = inputs.recv() {
        let mut batch = vec![first];
        batch.extend(inputs.try_iter().take(MAX_BATCH - 1));
        match learner.learn(&batch) {
            Ok(mut checkpoint) => {
                if let Some(weights) = checkpoint.frozen.take() {
                    progress.frozen.store(Some(Arc::new(weights)));
                }
                progress.checkpoint.store(Arc::new(checkpoint));
            }
            Err(error) => {
                progress.last_error.store(Some(Arc::new(error.to_string())));
                progress.errors.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
