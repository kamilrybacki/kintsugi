use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::thread;

use arc_swap::{ArcSwap, ArcSwapOption, Guard};

use super::FreezeError;
use super::backend::{BoxError, Checkpoint, Learner, TuningBackend, TuningTask};
use super::ready::Ready;
use crate::domain::TrainingStats;
use crate::feedback::Report;

/// Lessons waiting for the worker. Beyond that they are dropped, not waited for.
const QUEUE_CAPACITY: usize = 1024;
/// Most lessons handed to the learner at once.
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

/// Something to learn from.
#[derive(Debug)]
pub(super) enum Lesson {
    /// An input that a teacher has the answer to.
    Input(Vec<f32>),
    /// What became of a decision.
    Feedback(Report),
}

/// The current network of one function and the thread that keeps improving it.
pub(super) struct Engine {
    backend: Arc<dyn TuningBackend>,
    progress: Arc<Progress>,
    queue: SyncSender<Lesson>,
    dropped: AtomicU64,
}

/// Written by the worker, read by callers, never locked.
struct Progress {
    current: ArcSwap<Current>,
    /// The weights frozen last by this process, by hand or by the learner.
    frozen: ArcSwapOption<Ready>,
    errors: AtomicU64,
    last_error: ArcSwapOption<String>,
}

/// The latest network with its scores, as one consistent unit.
pub(super) struct Current {
    pub(super) network: Ready,
    pub(super) checkpoint: Checkpoint,
}

impl From<Checkpoint> for Current {
    fn from(checkpoint: Checkpoint) -> Self {
        Self {
            network: Ready::from(&checkpoint.weights),
            checkpoint,
        }
    }
}

impl Engine {
    pub(super) fn start(
        backend: Arc<dyn TuningBackend>,
        task: TuningTask,
    ) -> Result<Self, BoxError> {
        let name = format!("nemalite:{}", task.spec.name);
        let (mut checkpoint, learner) = backend.start(task)?;
        let frozen = checkpoint.frozen.take();
        let progress = Arc::new(Progress {
            current: ArcSwap::from_pointee(checkpoint.into()),
            frozen: ArcSwapOption::from_pointee(frozen.as_ref().map(Ready::from)),
            errors: AtomicU64::new(0),
            last_error: ArcSwapOption::empty(),
        });
        let (queue, lessons) = sync_channel(QUEUE_CAPACITY);
        let worker_progress = Arc::clone(&progress);
        // The worker ends when the engine, and with it the sending half, is dropped.
        thread::Builder::new()
            .name(name)
            .spawn(move || run_worker(learner, &lessons, &worker_progress))?;
        Ok(Self {
            backend,
            progress,
            queue,
            dropped: AtomicU64::new(0),
        })
    }

    pub(super) fn current(&self) -> Guard<Arc<Current>> {
        self.progress.current.load()
    }

    pub(super) fn frozen(&self) -> Guard<Option<Arc<Ready>>> {
        self.progress.frozen.load()
    }

    pub(super) fn freeze(&self, task: &TuningTask) -> Result<(), FreezeError> {
        let weights = self.backend.freeze(task)?;
        self.progress
            .frozen
            .store(Some(Arc::new((&weights).into())));
        Ok(())
    }

    /// Hands a lesson to the worker without ever waiting for it.
    pub(super) fn dispatch(&self, lesson: Lesson) -> Dispatch {
        let outcome = match self.queue.try_send(lesson) {
            Ok(()) => return Dispatch::Queued,
            Err(TrySendError::Full(_)) => Dispatch::QueueFull,
            Err(TrySendError::Disconnected(_)) => Dispatch::WorkerGone,
        };
        self.dropped.fetch_add(1, Ordering::Relaxed);
        outcome
    }

    pub(super) fn stats(&self, Current { checkpoint, .. }: &Current) -> TrainingStats {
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

fn run_worker(mut learner: Box<dyn Learner>, lessons: &Receiver<Lesson>, progress: &Progress) {
    while let Ok(first) = lessons.recv() {
        let (mut inputs, mut reports) = (Vec::new(), Vec::new());
        for lesson in std::iter::once(first).chain(lessons.try_iter().take(MAX_BATCH - 1)) {
            match lesson {
                Lesson::Input(input) => inputs.push(input),
                Lesson::Feedback(report) => reports.push(report),
            }
        }
        if !inputs.is_empty() {
            progress.note(learner.learn(&inputs));
        }
        if !reports.is_empty() {
            progress.note(learner.hear(&reports));
        }
    }
}

impl Progress {
    fn note(&self, outcome: Result<Checkpoint, BoxError>) {
        match outcome {
            Ok(mut checkpoint) => {
                if let Some(weights) = checkpoint.frozen.take() {
                    self.frozen.store(Some(Arc::new((&weights).into())));
                }
                self.current.store(Arc::new(checkpoint.into()));
            }
            Err(error) => {
                self.last_error.store(Some(Arc::new(error.to_string())));
                self.errors.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}
