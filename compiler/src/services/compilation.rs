use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::{EvalReport, EvalSuite, Rng, SampleError, TrainingSession};
use crate::ports::{
    ArtifactStore, EvalRunner, ModelTrainer, StoreError, TeacherError, TeacherProvider, TrainError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompilationConfig {
    /// Samples requested before the first training round.
    pub initial_samples: usize,
    /// Extra samples requested around the failures of each round.
    pub refinement_samples: usize,
    /// Training rounds before giving up.
    pub max_rounds: usize,
    pub seed: u64,
}

impl Default for CompilationConfig {
    fn default() -> Self {
        Self {
            initial_samples: 1024,
            refinement_samples: 256,
            max_rounds: 5,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompilationOutcome {
    pub weights: WeightArtifact,
    pub report: EvalReport,
    /// Training rounds it took.
    pub rounds: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum CompileError {
    #[error(transparent)]
    Teacher(#[from] TeacherError),
    #[error("the teacher returned an invalid sample: {0}")]
    InvalidSample(#[from] SampleError),
    #[error(transparent)]
    Train(#[from] TrainError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(
        "`{function}` is still not good enough after {rounds} round(s): \
         pass rate {}, latency {:?}", report.pass_rate(), report.latency
    )]
    NotAccepted {
        function: &'static str,
        rounds: usize,
        report: EvalReport,
    },
}

/// Compiles a spec from scratch: teach, train, evaluate and refine until accepted, then store.
#[derive(Clone, Debug)]
pub struct CompilationService<T, M, E, S> {
    pub teacher: T,
    pub trainer: M,
    pub evaluator: E,
    pub store: S,
    pub config: CompilationConfig,
}

impl<T, M, E, S> CompilationService<T, M, E, S>
where
    T: TeacherProvider,
    M: ModelTrainer,
    E: EvalRunner,
    S: ArtifactStore,
{
    pub async fn compile(
        &self,
        spec: &FunctionSpec,
        suite: &EvalSuite,
    ) -> Result<CompilationOutcome, CompileError> {
        let mut rng = Rng::seeded(self.config.seed ^ spec.hash.as_raw());
        let mut samples = self
            .teacher
            .synthesize_dataset(spec, self.config.initial_samples)
            .await?
            .encode(spec)?;

        let mut round = 1;
        loop {
            // Every round restarts from new random weights, which also escapes bad local minima.
            let weights = self.trainer.initialize(spec, &mut rng);
            let mut session = TrainingSession::new(weights, Rng::seeded(rng.next_u64()));
            self.trainer.fit(&mut session, &samples)?;

            let weights = session.weights;
            let report = self.evaluator.evaluate(spec, &weights, suite);
            if report.meets(&spec.acceptance) {
                self.store
                    .save(spec, &weights, report.loss, report.pass_rate())?;
                return Ok(CompilationOutcome {
                    weights,
                    report,
                    rounds: round,
                });
            }
            // Without failures only the latency is off, and more data will not change that.
            if round >= self.config.max_rounds || report.failures.is_empty() {
                return Err(CompileError::NotAccepted {
                    function: spec.name,
                    rounds: round,
                    report,
                });
            }

            let refinement = self
                .teacher
                .refine_on_failures(spec, &report.failures, self.config.refinement_samples)
                .await?;
            samples.extend(refinement.encode(spec)?);
            round += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use kintsugi::domain::{Acceptance, RawCase};
    use pollster::block_on;

    use super::*;
    use crate::domain::{Dataset, EncodedSample, EvalFailure, RawSample, SAMPLE_SPEC};

    /// Records in which order the ports are used.
    #[derive(Default)]
    struct Log(Mutex<Vec<String>>);

    impl Log {
        fn push(&self, event: impl Into<String>) {
            self.0.lock().unwrap().push(event.into());
        }
    }

    struct FakeTeacher {
        log: &'static Log,
        sample: RawSample,
    }

    impl TeacherProvider for FakeTeacher {
        async fn synthesize_dataset(
            &self,
            _: &FunctionSpec,
            count: usize,
        ) -> Result<Dataset, TeacherError> {
            self.log.push(format!("synthesize {count}"));
            Ok(Dataset::new(vec![self.sample.clone(); count]))
        }

        async fn refine_on_failures(
            &self,
            _: &FunctionSpec,
            failures: &[EvalFailure],
            count: usize,
        ) -> Result<Dataset, TeacherError> {
            self.log
                .push(format!("refine {} failure(s)", failures.len()));
            Ok(Dataset::new(vec![self.sample.clone(); count]))
        }

        async fn label(&self, _: &FunctionSpec, _: &[Vec<f32>]) -> Result<Dataset, TeacherError> {
            unreachable!("only shadow mode labels live inputs")
        }
    }

    struct FakeTrainer(&'static Log);

    impl ModelTrainer for FakeTrainer {
        fn initialize(&self, spec: &FunctionSpec, _: &mut Rng) -> WeightArtifact {
            WeightArtifact::zeroed(spec)
        }

        fn fit(
            &self,
            _: &mut TrainingSession,
            samples: &[EncodedSample],
        ) -> Result<f32, TrainError> {
            self.0.push(format!("fit {}", samples.len()));
            Ok(0.0)
        }

        fn step(&self, _: &mut TrainingSession, _: &[EncodedSample]) -> Result<f32, TrainError> {
            unreachable!("only shadow mode trains in steps")
        }
    }

    /// Reports one failure until the given round.
    struct FakeEvaluator {
        passes_in_round: usize,
        latency: Duration,
        round: Mutex<usize>,
    }

    impl EvalRunner for FakeEvaluator {
        fn evaluate(&self, _: &FunctionSpec, _: &WeightArtifact, _: &EvalSuite) -> EvalReport {
            let mut round = self.round.lock().unwrap();
            *round += 1;
            let failure = EvalFailure {
                input: vec![1.0, 0.0],
                expected: vec![1.0],
                actual: vec![0.0],
            };
            EvalReport {
                cases: 2,
                loss: 0.5,
                latency: self.latency,
                failures: vec![failure; usize::from(*round < self.passes_in_round)],
            }
        }
    }

    struct FakeStore(&'static Log);

    impl ArtifactStore for FakeStore {
        fn save(
            &self,
            _: &FunctionSpec,
            _: &WeightArtifact,
            loss: f32,
            pass_rate: f32,
        ) -> Result<(), StoreError> {
            self.0.push(format!("save {loss} {pass_rate}"));
            Ok(())
        }

        fn load(&self, _: &FunctionSpec) -> Result<Option<WeightArtifact>, StoreError> {
            Ok(None)
        }
    }

    fn run(
        passes_in_round: usize,
        latency: Duration,
        sample: RawSample,
    ) -> (Result<CompilationOutcome, CompileError>, Vec<String>) {
        let log: &'static Log = Box::leak(Box::default());
        let service = CompilationService {
            teacher: FakeTeacher { log, sample },
            trainer: FakeTrainer(log),
            evaluator: FakeEvaluator {
                passes_in_round,
                latency,
                round: Mutex::new(0),
            },
            store: FakeStore(log),
            config: CompilationConfig {
                initial_samples: 10,
                refinement_samples: 3,
                max_rounds: 3,
                seed: 0,
            },
        };
        let mut spec = SAMPLE_SPEC;
        spec.acceptance = Acceptance::new(1.0, Some(Duration::from_micros(100)));
        let case = RawCase {
            input: vec![1.0, 0.0],
            expected: vec![1.0],
        };
        let suite = EvalSuite::new(&spec, [case]).unwrap();
        let result = block_on(service.compile(&spec, &suite));
        let events = log.0.lock().unwrap().clone();
        (result, events)
    }

    fn valid_sample() -> RawSample {
        RawSample::new([1.0, 0.0], [1.0])
    }

    #[test]
    fn stores_as_soon_as_the_network_is_accepted() {
        let (result, events) = run(1, Duration::ZERO, valid_sample());
        assert_eq!(result.unwrap().rounds, 1);
        assert_eq!(events, ["synthesize 10", "fit 10", "save 0.5 1"]);
    }

    #[test]
    fn refines_with_a_growing_dataset() {
        let (result, events) = run(3, Duration::ZERO, valid_sample());
        assert_eq!(result.unwrap().rounds, 3);
        assert_eq!(
            events,
            [
                "synthesize 10",
                "fit 10",
                "refine 1 failure(s)",
                "fit 13",
                "refine 1 failure(s)",
                "fit 16",
                "save 0.5 1",
            ]
        );
    }

    #[test]
    fn gives_up_without_storing_anything() {
        let (result, events) = run(usize::MAX, Duration::ZERO, valid_sample());
        assert!(matches!(
            result,
            Err(CompileError::NotAccepted { rounds: 3, .. })
        ));
        assert!(!events.iter().any(|event| event.starts_with("save")));
    }

    #[test]
    fn does_not_ask_for_more_data_when_only_latency_is_off() {
        let (result, events) = run(1, Duration::from_millis(1), valid_sample());
        assert!(matches!(
            result,
            Err(CompileError::NotAccepted { rounds: 1, .. })
        ));
        assert_eq!(events, ["synthesize 10", "fit 10"]);
    }

    #[test]
    fn invalid_teacher_output_stops_the_compilation() {
        let (result, events) = run(1, Duration::ZERO, RawSample::new([1.0], [1.0]));
        assert!(matches!(result, Err(CompileError::InvalidSample(_))));
        assert_eq!(events, ["synthesize 10"]);
    }
}
