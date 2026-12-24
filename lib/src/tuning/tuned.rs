use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use arc_swap::ArcSwapOption;

use super::backend::{BoxError, TuningBackend, TuningTask, installed};
use super::engine::{Dispatch, Engine};
use crate::domain::{
    Acceptance, EvalSuiteFn, FunctionSpec, RawCase, TrainingStats, WeightArtifact,
};
use crate::encoding::{FeatureDecode, FeatureEncode, decode, encode, natural};

/// A neural function in shadow mode. `#[neural_fn]` generates one per function; get it with
/// `f::unfreeze()`.
///
/// Tuning starts with the first [`call`](Self::call) and goes on in the background for as long as
/// the process lives.
pub struct Tuned<I: 'static, O: 'static> {
    spec: FunctionSpec,
    eval_suite: &'static [EvalSuiteFn<I, O>],
    /// Weights that were frozen when this binary was built.
    baked: Option<&'static [u8]>,
    /// `baked`, decoded on first use. `None` if there are none for the current feature layout.
    baked_weights: OnceLock<Option<WeightArtifact>>,
    /// Weights frozen by this process; they take precedence over the baked ones.
    promoted: ArcSwapOption<WeightArtifact>,
    engine: OnceLock<Engine>,
}

/// Answer of a function in shadow mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TunedOutput<O> {
    /// Prediction of the network as it is right now.
    pub value: O,
    /// Scores of the very network that made the prediction.
    pub stats: TrainingStats,
    /// Whether this input is going to be learned from.
    pub dispatch: Dispatch,
}

#[derive(Debug)]
pub enum FreezeError {
    /// The function has not been called in shadow mode yet, so there is nothing to freeze.
    NotStarted,
    /// The current weights do not meet the acceptance criteria of the spec.
    NotAccepted {
        acceptance: Acceptance,
        pass_rate: f32,
        latency: Duration,
    },
    /// The weights could not be written.
    Persist(BoxError),
}

impl fmt::Display for FreezeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotStarted => f.write_str("nothing has been tuned yet"),
            Self::NotAccepted {
                acceptance,
                pass_rate,
                latency,
            } => write!(
                f,
                "the network is not good enough: pass rate {pass_rate}, latency {latency:?}; \
                 required: {acceptance}"
            ),
            Self::Persist(error) => write!(f, "could not store the weights: {error}"),
        }
    }
}

impl std::error::Error for FreezeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Persist(error) => Some(&**error),
            Self::NotStarted | Self::NotAccepted { .. } => None,
        }
    }
}

impl<I: FeatureEncode, O: FeatureDecode> Tuned<I, O> {
    #[doc(hidden)]
    pub const fn new(
        spec: FunctionSpec,
        eval_suite: &'static [EvalSuiteFn<I, O>],
        baked: Option<&'static [u8]>,
    ) -> Self {
        Self {
            spec,
            eval_suite,
            baked,
            baked_weights: OnceLock::new(),
            promoted: ArcSwapOption::const_empty(),
            engine: OnceLock::new(),
        }
    }

    pub fn spec(&self) -> &FunctionSpec {
        &self.spec
    }

    /// All cases of the function's eval suites, with their types erased.
    pub fn eval_suite(&self) -> Vec<RawCase> {
        self.eval_suite
            .iter()
            .flat_map(|suite| suite())
            .map(|case| RawCase {
                input: natural(&case.input),
                expected: natural(&case.expected),
            })
            .collect()
    }

    /// Answers from the current network and queues `input` for learning. Never waits for the
    /// teacher or for training, except that the very first call sets everything up.
    ///
    /// # Panics
    /// On the first call, if no backend is [installed](super::install) or it refuses to start.
    pub fn call(&self, input: I) -> TunedOutput<O> {
        let engine = self.engine();
        let checkpoint = engine.checkpoint();
        TunedOutput {
            value: infer(&checkpoint.weights, &input),
            dispatch: engine.dispatch(natural(&input)),
            stats: engine.stats(&checkpoint),
        }
    }

    /// Scores of the current network, or `None` before the first [`call`](Self::call).
    pub fn stats(&self) -> Option<TrainingStats> {
        let engine = self.engine.get()?;
        Some(engine.stats(&engine.checkpoint()))
    }

    /// Why the most recent failed learning step failed. [`TrainingStats::errors`] counts them.
    pub fn last_error(&self) -> Option<Arc<String>> {
        self.engine.get()?.last_error()
    }

    /// Makes the current network the frozen one: stores it for the next build and serves it from
    /// the plain function in this process. Tuning goes on unaffected.
    pub fn freeze(&self) -> Result<(), FreezeError> {
        let engine = self.engine.get().ok_or(FreezeError::NotStarted)?;
        let checkpoint = Arc::clone(&engine.checkpoint());
        let (pass_rate, latency) = (checkpoint.pass_rate, checkpoint.latency);
        if !self.spec.acceptance.is_met_by(pass_rate, latency) {
            return Err(FreezeError::NotAccepted {
                acceptance: self.spec.acceptance,
                pass_rate,
                latency,
            });
        }
        engine
            .backend
            .persist(&self.spec, &checkpoint)
            .map_err(FreezeError::Persist)?;
        self.promoted
            .store(Some(Arc::new(checkpoint.weights.clone())));
        Ok(())
    }

    /// Body of the plain function in builds with online tuning.
    ///
    /// # Panics
    /// If there are no frozen weights. Without online tuning this is a compile error instead.
    #[doc(hidden)]
    pub fn call_frozen(&self, input: &I) -> O {
        if let Some(weights) = &*self.promoted.load() {
            return infer(weights, input);
        }
        let baked = self.baked_weights.get_or_init(|| {
            let weights = WeightArtifact::from_bytes(self.baked?).ok()?;
            weights.belongs_to(&self.spec).then_some(weights)
        });
        let name = self.spec.name;
        let weights = baked.as_ref().unwrap_or_else(|| {
            panic!("`{name}` has no frozen weights yet; tune it and call `{name}::freeze()` first")
        });
        infer(weights, input)
    }

    fn engine(&self) -> &Engine {
        self.engine.get_or_init(|| {
            let backend = installed().unwrap_or_else(|| {
                panic!(
                    "`{}` cannot be tuned: no backend, call `kintsugi::tuning::install` at startup",
                    self.spec.name
                )
            });
            self.start(backend)
        })
    }

    fn start(&self, backend: Arc<dyn TuningBackend>) -> Engine {
        let task = TuningTask {
            spec: self.spec,
            eval_suite: self.eval_suite(),
        };
        Engine::start(backend, task)
            .unwrap_or_else(|error| panic!("`{}` cannot be tuned: {error}", self.spec.name))
    }
}

impl<I, O> fmt::Debug for Tuned<I, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tuned")
            .field("spec", &self.spec)
            .field("started", &self.engine.get().is_some())
            .finish_non_exhaustive()
    }
}

fn infer<I: FeatureEncode, O: FeatureDecode>(weights: &WeightArtifact, input: &I) -> O {
    let shape = weights.shape;
    let mut features = vec![0.0; shape.inputs];
    let mut hidden = vec![0.0; shape.hidden];
    let mut output = vec![0.0; shape.outputs];
    encode(input, &mut features);
    weights
        .network()
        .forward(&features, &mut hidden, &mut output);
    decode(&mut output)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::time::Instant;

    use super::*;
    use crate::domain::{EvalCase, SpecHash};
    use crate::tuning::{Checkpoint, Learner};

    const SPEC: FunctionSpec = FunctionSpec {
        hash: SpecHash::from_raw(7),
        name: "double",
        module: "tests",
        behavior: "",
        acceptance: Acceptance::new(0.9, None),
        inputs: <f32 as FeatureEncode>::FEATURES,
        outputs: <f32 as FeatureEncode>::FEATURES,
        activation: <f32 as FeatureDecode>::ACTIVATION,
        hidden: 1,
        crate_root: "",
    };

    fn cases() -> Vec<EvalCase<f32, f32>> {
        vec![EvalCase::new(1.0, 2.0)]
    }

    /// `f(x) = relu(x) * factor`
    fn checkpoint(factor: f32, pass_rate: f32, samples: u64) -> Checkpoint {
        let mut weights = WeightArtifact::zeroed(&SPEC);
        weights.params = vec![1.0, 0.0, factor, 0.0];
        Checkpoint {
            weights,
            eval_loss: 2.0 - factor,
            pass_rate,
            latency: Duration::ZERO,
            samples,
        }
    }

    type Lesson = Result<Checkpoint, BoxError>;

    /// Learns exactly what the test tells it to, when the test tells it to.
    struct ScriptedLearner {
        lessons: Receiver<Lesson>,
        seen: Sender<Vec<Vec<f32>>>,
    }

    impl Learner for ScriptedLearner {
        fn learn(&mut self, inputs: &[Vec<f32>]) -> Lesson {
            let _ = self.seen.send(inputs.to_vec());
            self.lessons.recv().expect("the script ended: worker dies")
        }
    }

    struct ScriptedBackend {
        learner: Mutex<Option<ScriptedLearner>>,
        persisted: Arc<Mutex<Vec<Checkpoint>>>,
    }

    impl TuningBackend for ScriptedBackend {
        fn start(&self, task: TuningTask) -> Result<(Checkpoint, Box<dyn Learner>), BoxError> {
            assert_eq!(task.eval_suite[0].expected, [2.0]);
            let learner = self.learner.lock().unwrap().take().unwrap();
            Ok((checkpoint(0.0, 0.0, 0), Box::new(learner)))
        }

        fn persist(&self, _: &FunctionSpec, checkpoint: &Checkpoint) -> Result<(), BoxError> {
            self.persisted.lock().unwrap().push(checkpoint.clone());
            Ok(())
        }
    }

    struct Fixture {
        tuned: Tuned<f32, f32>,
        teach: Sender<Lesson>,
        seen: Receiver<Vec<Vec<f32>>>,
        persisted: Arc<Mutex<Vec<Checkpoint>>>,
    }

    fn fixture() -> Fixture {
        let (teach, lessons) = channel();
        let (seen_sender, seen) = channel();
        let persisted = Arc::default();
        let tuned = Tuned::new(SPEC, &[cases], None);
        let backend = ScriptedBackend {
            learner: Mutex::new(Some(ScriptedLearner {
                lessons,
                seen: seen_sender,
            })),
            persisted: Arc::clone(&persisted),
        };
        let engine = tuned.start(Arc::new(backend));
        assert!(tuned.engine.set(engine).is_ok());
        Fixture {
            tuned,
            teach,
            seen,
            persisted,
        }
    }

    fn wait_until(condition: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !condition() {
            assert!(Instant::now() < deadline, "timed out");
            std::thread::yield_now();
        }
    }

    #[test]
    fn answers_immediately_and_swaps_in_new_weights_later() {
        let f = fixture();
        // The learner is blocked at this point, so an answer proves that `call` does not wait.
        let before = f.tuned.call(3.0);
        assert_eq!(before.value, 0.0);
        assert_eq!(before.stats.eval_loss, 2.0);
        assert_eq!(before.dispatch, Dispatch::Queued);
        assert_eq!(f.seen.recv().unwrap(), [[3.0]]);

        f.teach.send(Ok(checkpoint(2.0, 1.0, 1))).unwrap();
        wait_until(|| f.tuned.stats().unwrap().samples == 1);
        let after = f.tuned.call(3.0);
        assert_eq!(after.value, 6.0);
        assert_eq!(after.stats.eval_loss, 0.0);
    }

    #[test]
    fn a_full_queue_drops_inputs_instead_of_blocking() {
        let f = fixture();
        f.tuned.call(0.0);
        f.seen.recv().unwrap();
        // The worker is busy with the first input; fill the queue behind it.
        let outcomes: Vec<_> = (0..1100).map(|_| f.tuned.call(1.0).dispatch).collect();
        assert_eq!(outcomes[1023], Dispatch::Queued);
        assert_eq!(outcomes[1024], Dispatch::QueueFull);
        assert_eq!(f.tuned.stats().unwrap().dropped, 1100 - 1024);
    }

    #[test]
    fn queued_inputs_are_learned_in_batches() {
        let f = fixture();
        f.tuned.call(0.0);
        assert_eq!(f.seen.recv().unwrap().len(), 1);
        for _ in 0..40 {
            f.tuned.call(1.0);
        }
        f.teach.send(Ok(checkpoint(1.0, 0.5, 1))).unwrap();
        assert_eq!(f.seen.recv().unwrap().len(), 32);
        f.teach.send(Ok(checkpoint(1.0, 0.5, 33))).unwrap();
        assert_eq!(f.seen.recv().unwrap().len(), 8);
    }

    #[test]
    fn a_failed_step_is_reported_and_keeps_the_old_weights() {
        let f = fixture();
        f.tuned.call(1.0);
        f.teach.send(Err("teacher is offline".into())).unwrap();
        wait_until(|| f.tuned.stats().unwrap().errors == 1);
        assert_eq!(*f.tuned.last_error().unwrap(), "teacher is offline");
        assert_eq!(f.tuned.call(1.0).value, 0.0);

        f.teach.send(Ok(checkpoint(2.0, 1.0, 1))).unwrap();
        wait_until(|| f.tuned.stats().unwrap().samples == 1);
    }

    #[test]
    fn a_dead_worker_is_visible_but_does_not_stop_answers() {
        let f = fixture();
        drop(f.teach);
        f.tuned.call(1.0);
        wait_until(|| f.tuned.call(1.0).dispatch == Dispatch::WorkerGone);
        assert_eq!(f.tuned.call(1.0).value, 0.0);
    }

    #[test]
    fn freezing_requires_acceptance() {
        let f = fixture();
        let error = f.tuned.freeze().unwrap_err();
        assert!(matches!(error, FreezeError::NotAccepted { .. }), "{error}");
        assert_eq!(f.persisted.lock().unwrap().len(), 0);

        f.tuned.call(1.0);
        f.teach.send(Ok(checkpoint(2.0, 1.0, 1))).unwrap();
        wait_until(|| f.tuned.stats().unwrap().samples == 1);
        f.tuned.freeze().unwrap();
        assert_eq!(*f.persisted.lock().unwrap(), [checkpoint(2.0, 1.0, 1)]);
    }

    #[test]
    fn frozen_weights_do_not_follow_further_tuning() {
        let f = fixture();
        f.tuned.call(1.0);
        f.teach.send(Ok(checkpoint(2.0, 1.0, 1))).unwrap();
        wait_until(|| f.tuned.stats().unwrap().samples == 1);
        f.tuned.freeze().unwrap();

        f.tuned.call(1.0);
        f.teach.send(Ok(checkpoint(9.0, 0.0, 2))).unwrap();
        wait_until(|| f.tuned.stats().unwrap().samples == 2);
        assert_eq!(f.tuned.call(1.0).value, 9.0);
        assert_eq!(f.tuned.call_frozen(&1.0), 2.0);
    }

    #[test]
    fn baked_weights_are_served_unless_they_are_outdated() {
        let serve = |bytes: Vec<u8>| {
            let tuned = Tuned::<f32, f32>::new(SPEC, &[cases], Some(bytes.leak()));
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tuned.call_frozen(&1.5)))
        };
        let mut weights = checkpoint(2.0, 1.0, 0).weights;
        assert_eq!(serve(weights.to_bytes()).unwrap(), 3.0);
        weights.schema ^= 1;
        assert!(serve(weights.to_bytes()).is_err());
    }

    #[test]
    fn nothing_to_freeze_before_the_first_call() {
        let tuned = Tuned::<f32, f32>::new(SPEC, &[cases], None);
        assert!(matches!(tuned.freeze(), Err(FreezeError::NotStarted)));
        assert_eq!(tuned.stats(), None);
    }
}
