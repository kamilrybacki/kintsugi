use std::fmt;
use std::sync::{Arc, OnceLock};

use super::backend::{BoxError, TuningBackend, TuningTask, installed};
use super::engine::{Dispatch, Engine, Lesson};
use crate::domain::{
    EvalSuiteFn, FunctionSpec, GoalFn, LawFn, RawCase, RawGoal, RawLaw, TrainingStats,
    WeightArtifact,
};
use crate::encoding::{FeatureDecode, FeatureEncode, decode, encode, natural};
use crate::feedback::{Decision, Origin, RecallError, Report};

/// A nematic function in shadow mode. `#[nematic_fn]` generates one per function; get it with
/// `f::unfreeze()`.
///
/// Tuning starts with the first [`call`](Self::call) and goes on in the background for as long as
/// the process lives.
pub struct Tuned<I: 'static, O: 'static> {
    spec: FunctionSpec,
    eval_suite: &'static [EvalSuiteFn<I, O>],
    laws: &'static [LawFn<O>],
    /// With their names.
    goals: &'static [(&'static str, GoalFn<O>)],
    /// Weights that were frozen when this binary was built.
    baked: Option<&'static [u8]>,
    /// `baked`, decoded on first use. `None` if there are none for the current feature layout.
    baked_weights: OnceLock<Option<WeightArtifact>>,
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

/// Why there are no new weights to ship.
#[derive(Debug)]
pub enum FreezeError {
    /// There are no labels yet: the function was never called in shadow mode, or the teacher has not
    /// answered so far.
    NotStarted,
    /// The labels collected so far do not yield a network that gets everything right.
    NotReady {
        /// Eval cases the best attempt got wrong.
        failed_cases: usize,
        /// All eval cases.
        cases: usize,
        /// Laws that could not be proven, with the reason.
        unproven_laws: Vec<String>,
        /// Goals whose limits were missed, and by how much.
        unmet_goals: Vec<String>,
    },
    /// Something else went wrong, for example the weights could not be written.
    Failed(BoxError),
}

impl fmt::Display for FreezeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotStarted => f.write_str("nothing has been labelled yet"),
            Self::NotReady {
                failed_cases,
                cases,
                unproven_laws,
                unmet_goals,
            } => {
                write!(f, "not ready: {failed_cases} of {cases} eval cases fail")?;
                for problem in unproven_laws.iter().chain(unmet_goals) {
                    write!(f, "; {problem}")?;
                }
                Ok(())
            }
            Self::Failed(error) => write!(f, "could not freeze: {error}"),
        }
    }
}

impl std::error::Error for FreezeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Failed(error) => Some(&**error),
            Self::NotStarted | Self::NotReady { .. } => None,
        }
    }
}

impl<I: FeatureEncode, O: FeatureDecode> Tuned<I, O> {
    #[doc(hidden)]
    pub const fn new(
        spec: FunctionSpec,
        eval_suite: &'static [EvalSuiteFn<I, O>],
        laws: &'static [LawFn<O>],
        goals: &'static [(&'static str, GoalFn<O>)],
        baked: Option<&'static [u8]>,
    ) -> Self {
        Self {
            spec,
            eval_suite,
            laws,
            goals,
            baked,
            baked_weights: OnceLock::new(),
            engine: OnceLock::new(),
        }
    }

    /// What the function was declared with.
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

    /// All laws of the function, with their output type erased.
    pub fn laws(&self) -> Vec<RawLaw> {
        self.laws.iter().map(|law| law().into()).collect()
    }

    /// All goals of the function, with their output type erased.
    pub fn goals(&self) -> Vec<RawGoal> {
        let goals = self.goals.iter();
        goals.map(|(name, goal)| goal().named(name)).collect()
    }

    /// Everything a [`TuningBackend`] needs to know about this function.
    pub fn task(&self) -> TuningTask {
        TuningTask {
            spec: self.spec,
            eval_suite: self.eval_suite(),
            laws: self.laws(),
            goals: self.goals(),
        }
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
            dispatch: engine.dispatch(Lesson::Input(natural(&input))),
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

    /// Trains the weights to ship from all labels collected so far, stores them for the next build
    /// and serves them from the plain function in this process. Tuning goes on unaffected.
    ///
    /// All eval cases have to pass and all laws have to be proven. The same labels always yield the
    /// same bytes. Takes some milliseconds, so keep it off the hot path.
    pub fn freeze(&self) -> Result<(), FreezeError> {
        let engine = self.engine.get().ok_or(FreezeError::NotStarted)?;
        engine.freeze(&self.task())
    }

    /// Body of the plain function in builds with online tuning.
    ///
    /// # Panics
    /// If there are no frozen weights. Without online tuning this is a compile error instead.
    #[doc(hidden)]
    pub fn call_frozen(&self, input: &I) -> O {
        // Weights frozen by this process take precedence over the baked ones.
        if let Some(engine) = self.engine.get()
            && let Some(weights) = &*engine.frozen()
        {
            return infer(weights, input);
        }
        let name = self.spec.name;
        let weights = self.baked().unwrap_or_else(|| {
            panic!("`{name}` has no frozen weights yet; tune it and call `{name}::freeze()` first")
        });
        infer(weights, input)
    }

    /// Weights that were frozen when this binary was built, if they still fit.
    fn baked(&self) -> Option<&WeightArtifact> {
        #[cfg(feature = "sealed")]
        if let Err(error) = self.unlock() {
            panic!("`{}` is sealed: {error}", self.spec.name);
        }
        let weights = self.baked_weights.get_or_init(|| {
            let weights = WeightArtifact::from_bytes(self.baked?).ok()?;
            weights.belongs_to(&self.spec).then_some(weights)
        });
        weights.as_ref()
    }

    /// Answers like the plain function, and waits for what becomes of it. If a backend is
    /// [installed](super::install), it learns from that.
    ///
    /// As long as nothing is frozen, the answer comes from the current network, and from the laws
    /// wherever they have one.
    ///
    /// # Panics
    /// If there is neither a frozen network nor a backend, or if the backend refuses to start.
    pub fn decide(&'static self, input: I) -> Decision<O> {
        let values = natural(&input);
        // Now rather than when somebody drops the decision.
        let engine = installed().map(|_| self.engine());
        let answer = match engine {
            Some(engine) if engine.frozen().is_none() && self.baked().is_none() => {
                let laws = self.laws();
                match laws
                    .iter()
                    .find(|law| law.covers(self.spec.inputs, &values))
                {
                    Some(law) => O::read(&law.expected),
                    None => infer(&engine.checkpoint().weights, &input),
                }
            }
            _ => self.call_frozen(&input),
        };
        Decision::new(self, values, answer)
    }

    /// The decision that [`Decision::keep`] turned into this text.
    pub fn recall(&'static self, text: &str) -> Result<Decision<O>, RecallError> {
        if installed().is_some() {
            self.engine();
        }
        Decision::recall(self, text)
    }

    /// Decrypts the weights that were frozen when this binary was built, if they are
    /// [sealed](crate::sealed). Without any there still has to be a key, because labels need it too.
    #[cfg(feature = "sealed")]
    pub fn unlock(&self) -> Result<(), crate::sealed::SealError> {
        if !self.spec.sealed || self.baked_weights.get().is_some() {
            return Ok(());
        }
        let key = crate::sealed::key()?;
        if let Some(bytes) = self.baked {
            let weights = WeightArtifact::unseal(bytes, key)?;
            let weights = weights.belongs_to(&self.spec).then_some(weights);
            // Another thread may have been faster, with the same result.
            let _ = self.baked_weights.set(weights);
        }
        Ok(())
    }

    fn engine(&self) -> &Engine {
        self.engine.get_or_init(|| {
            let backend = installed().unwrap_or_else(|| {
                panic!(
                    "`{}` cannot be tuned: no backend, call `nemalite::tuning::install` at startup",
                    self.spec.name
                )
            });
            self.start(backend)
        })
    }

    fn start(&self, backend: Arc<dyn TuningBackend>) -> Engine {
        Engine::start(backend, self.task())
            .unwrap_or_else(|error| panic!("`{}` cannot be tuned: {error}", self.spec.name))
    }
}

impl<I: FeatureEncode> Tuned<I, bool> {
    /// Like [`decide`](Self::decide), but gives the other answer with this chance, so that
    /// [scores](Decision::scored) have something to be compared with. Never where a law decides.
    ///
    /// More than 0.5 counts as 0.5.
    pub fn explore(&'static self, input: I, share: f32) -> Decision<bool> {
        self.decide(input).exploring(&self.laws(), share)
    }
}

impl<I, O> Origin for Tuned<I, O> {
    fn spec(&self) -> &FunctionSpec {
        &self.spec
    }

    fn learn(&self, report: Report) {
        if let Some(engine) = self.engine.get() {
            engine.dispatch(Lesson::Feedback(report));
        }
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
    use std::time::{Duration, Instant};

    use super::*;
    use crate::domain::{EvalCase, Hidden, SpecHash};
    use crate::tuning::{Checkpoint, Learner};

    const SPEC: FunctionSpec = FunctionSpec {
        hash: SpecHash::from_raw(7),
        name: "double",
        module: "tests",
        behavior: "",
        inputs: <f32 as FeatureEncode>::FEATURES,
        outputs: <f32 as FeatureEncode>::FEATURES,
        activation: <f32 as FeatureDecode>::ACTIVATION,
        hidden: Hidden::Neurons(1),
        sealed: false,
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
            agreement: None,
            samples,
            frozen: None,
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
        frozen: Mutex<Vec<Result<WeightArtifact, FreezeError>>>,
    }

    impl TuningBackend for ScriptedBackend {
        fn start(&self, task: TuningTask) -> Result<(Checkpoint, Box<dyn Learner>), BoxError> {
            assert_eq!(task.eval_suite[0].expected, [2.0]);
            let learner = self.learner.lock().unwrap().take().unwrap();
            Ok((checkpoint(0.0, 0.0, 0), Box::new(learner)))
        }

        fn freeze(&self, _: &TuningTask) -> Result<WeightArtifact, FreezeError> {
            self.frozen.lock().unwrap().pop().unwrap()
        }
    }

    struct Fixture {
        tuned: Tuned<f32, f32>,
        teach: Sender<Lesson>,
        seen: Receiver<Vec<Vec<f32>>>,
    }

    fn fixture() -> Fixture {
        let (teach, lessons) = channel();
        let (seen_sender, seen) = channel();
        let tuned = Tuned::new(SPEC, &[cases], &[], &[], None);
        let backend = ScriptedBackend {
            learner: Mutex::new(Some(ScriptedLearner {
                lessons,
                seen: seen_sender,
            })),
            // Taken from the end: the first attempt is refused, the second one works.
            frozen: Mutex::new(vec![
                Ok(checkpoint(2.0, 1.0, 1).weights),
                Err(FreezeError::NotReady {
                    failed_cases: 1,
                    cases: 1,
                    unproven_laws: vec![],
                    unmet_goals: vec![],
                }),
            ]),
        };
        let engine = tuned.start(Arc::new(backend));
        assert!(tuned.engine.set(engine).is_ok());
        Fixture { tuned, teach, seen }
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
    fn frozen_weights_come_from_the_backend_and_do_not_follow_further_tuning() {
        let f = fixture();
        f.tuned.call(1.0);
        let refused = f.tuned.freeze().unwrap_err();
        assert_eq!(refused.to_string(), "not ready: 1 of 1 eval cases fail");

        f.tuned.freeze().unwrap();
        f.teach.send(Ok(checkpoint(9.0, 0.0, 2))).unwrap();
        wait_until(|| f.tuned.stats().unwrap().samples == 2);
        assert_eq!(f.tuned.call(1.0).value, 9.0);
        assert_eq!(f.tuned.call_frozen(&1.0), 2.0);
    }

    #[test]
    fn weights_frozen_by_the_learner_are_served() {
        let f = fixture();
        f.tuned.call(1.0);
        let better = Checkpoint {
            frozen: Some(checkpoint(5.0, 1.0, 1).weights),
            ..checkpoint(9.0, 1.0, 1)
        };
        f.teach.send(Ok(better)).unwrap();
        wait_until(|| f.tuned.stats().unwrap().samples == 1);
        assert_eq!(f.tuned.call_frozen(&1.0), 5.0);
        // Steps without new weights leave them alone.
        f.tuned.call(1.0);
        f.teach.send(Ok(checkpoint(9.0, 1.0, 2))).unwrap();
        wait_until(|| f.tuned.stats().unwrap().samples == 2);
        assert_eq!(f.tuned.call_frozen(&1.0), 5.0);
    }

    #[test]
    fn baked_weights_are_served_unless_they_are_outdated() {
        let serve = |bytes: Vec<u8>| {
            let tuned = Tuned::<f32, f32>::new(SPEC, &[cases], &[], &[], Some(bytes.leak()));
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tuned.call_frozen(&1.5)))
        };
        let mut weights = checkpoint(2.0, 1.0, 0).weights;
        assert_eq!(serve(weights.to_bytes()).unwrap(), 3.0);
        weights.schema ^= 1;
        assert!(serve(weights.to_bytes()).is_err());
    }

    #[test]
    fn nothing_to_freeze_before_the_first_call() {
        let tuned = Tuned::<f32, f32>::new(SPEC, &[cases], &[], &[], None);
        assert!(matches!(tuned.freeze(), Err(FreezeError::NotStarted)));
        assert_eq!(tuned.stats(), None);
    }
}
