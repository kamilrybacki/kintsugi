use nemalite::WeightArtifact;

use super::building::{BuildConfig, BuildError, Builder, Built, Shortcomings};
use crate::domain::{LabelSet, SampleError, Task};
use crate::ports::{
    ArtifactStore, EvalRunner, LawProver, ModelTrainer, Provenance, StoreError, TeacherError,
    TeacherProvider,
};

/// How many labels to ask for, and when to give up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompilationConfig {
    /// Labels requested before the first training round.
    pub initial_samples: usize,
    /// Extra labels requested around the failures of each round.
    pub refinement_samples: usize,
    /// Rounds of asking the teacher before giving up.
    pub max_rounds: usize,
    /// Keep the labels in `.nemalite/labels/`, so that compiling again neither costs anything nor
    /// changes the result. The inputs are made up, so this gives nothing away.
    pub record_labels: bool,
    pub build: BuildConfig,
}

impl Default for CompilationConfig {
    fn default() -> Self {
        Self {
            initial_samples: 1024,
            refinement_samples: 256,
            max_rounds: 5,
            record_labels: true,
            build: BuildConfig::default(),
        }
    }
}

/// Weights that passed everything, and what they took.
#[derive(Clone, Debug, PartialEq)]
pub struct CompilationOutcome {
    pub weights: WeightArtifact,
    /// Labelled inputs the weights were trained on.
    pub labels: usize,
    /// Rounds it took.
    pub rounds: usize,
}

/// Why there are no weights.
#[derive(Debug, thiserror::Error)]
pub enum CompileError {
    #[error(transparent)]
    Teacher(#[from] TeacherError),
    #[error("the teacher returned an invalid sample: {0}")]
    InvalidSample(#[from] SampleError),
    #[error(transparent)]
    Build(BuildError),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("`{function}` is still not ready after {rounds} round(s): {shortcomings}")]
    NotReady {
        function: &'static str,
        rounds: usize,
        shortcomings: Shortcomings,
    },
}

/// Compiles a function from scratch: ask the teacher, build, ask again around whatever failed.
///
/// Labels recorded earlier are used first; the teacher is only asked if they are not enough.
#[derive(Clone, Debug)]
pub struct CompilationService<T, M, E, P, S> {
    pub teacher: T,
    pub trainer: M,
    pub evaluator: E,
    pub prover: P,
    pub store: S,
    pub config: CompilationConfig,
}

impl<T, M, E, P, S> CompilationService<T, M, E, P, S>
where
    T: TeacherProvider,
    M: ModelTrainer,
    E: EvalRunner,
    P: LawProver,
    S: ArtifactStore,
{
    /// Asks for labels and trains until everything passes, then stores the weights.
    pub async fn compile(&self, task: &Task) -> Result<CompilationOutcome, CompileError> {
        let spec = &task.spec;
        let builder = Builder {
            trainer: &self.trainer,
            evaluator: &self.evaluator,
            prover: &self.prover,
            config: self.config.build,
        };
        let mut labels = self.store.load_labels(spec)?;
        if labels.is_empty() {
            let count = self.config.initial_samples;
            let dataset = self.teacher.synthesize_dataset(spec, count).await?;
            dataset.encode(spec)?;
            labels.extend(dataset);
            self.record(task, &labels)?;
        }

        let mut round = 1;
        loop {
            let shortcomings = match builder.build_watched(task, &labels, &mut |_| {}) {
                Ok(Built { weights, goals, .. }) => {
                    let provenance = Provenance {
                        labels: labels.len(),
                        eval_cases: task.suite.cases().len(),
                        laws: task.laws().len(),
                    };
                    self.store.save(spec, &weights, provenance)?;
                    self.store.note_goals(spec, &goals)?;
                    return Ok(CompilationOutcome {
                        weights,
                        labels: labels.len(),
                        rounds: round,
                    });
                }
                Err(BuildError::NotReady(shortcomings)) => shortcomings,
                Err(error) => return Err(CompileError::Build(error)),
            };
            // Labels around failed eval cases do not help with laws, which bring their own.
            if round >= self.config.max_rounds || shortcomings.report.is_perfect() {
                return Err(CompileError::NotReady {
                    function: spec.name,
                    rounds: round,
                    shortcomings,
                });
            }

            let count = self.config.refinement_samples;
            let failures = &shortcomings.report.failures;
            let dataset = self
                .teacher
                .refine_on_failures(spec, failures, count)
                .await?;
            dataset.encode(spec)?;
            labels.extend(dataset);
            self.record(task, &labels)?;
            round += 1;
        }
    }

    /// Right after every answer of the teacher, so that nothing paid for is ever lost.
    fn record(&self, task: &Task, labels: &LabelSet) -> Result<(), StoreError> {
        if self.config.record_labels {
            self.store.save_labels(&task.spec, labels)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use nemalite::FunctionSpec;
    use nemalite::domain::{RawCase, Shape};
    use pollster::block_on;

    use super::*;
    use crate::adapters::BoundProver;
    use crate::domain::{
        Dataset, EncodedSample, EvalFailure, EvalReport, EvalSuite, LockedError, Progress,
        RawSample, Rng, SAMPLE_SPEC, TrainingSession,
    };
    use crate::ports::Practice;
    use crate::ports::TrainError;

    /// Records in which order the ports are used.
    #[derive(Default)]
    struct Log(Mutex<Vec<String>>);

    impl Log {
        fn push(&self, event: impl Into<String>) {
            self.0.lock().unwrap().push(event.into());
        }
    }

    /// Hands out inputs nobody has seen before, or invalid ones.
    struct FakeTeacher {
        log: &'static Log,
        next: Mutex<f32>,
        valid: bool,
    }

    impl FakeTeacher {
        fn samples(&self, count: usize) -> Dataset {
            let mut next = self.next.lock().unwrap();
            let samples = (0..count).map(|_| {
                *next += 0.001;
                let input = if self.valid { vec![*next, 0.0] } else { vec![] };
                RawSample::new(input, [1.0])
            });
            Dataset::new(samples.collect())
        }
    }

    impl TeacherProvider for FakeTeacher {
        async fn synthesize_dataset(
            &self,
            _: &FunctionSpec,
            count: usize,
        ) -> Result<Dataset, TeacherError> {
            self.log.push(format!("synthesize {count}"));
            Ok(self.samples(count))
        }

        async fn refine_on_failures(
            &self,
            _: &FunctionSpec,
            failures: &[EvalFailure],
            count: usize,
        ) -> Result<Dataset, TeacherError> {
            self.log
                .push(format!("refine {} failure(s)", failures.len()));
            Ok(self.samples(count))
        }

        async fn label(&self, _: &FunctionSpec, _: &[Vec<f32>]) -> Result<Dataset, TeacherError> {
            unreachable!("only shadow mode labels live inputs")
        }
    }

    struct FakeTrainer(&'static Log);

    impl ModelTrainer for FakeTrainer {
        fn secret(&self, _: &FunctionSpec) -> Result<u64, LockedError> {
            Ok(0)
        }

        fn initialize_in(&self, spec: &FunctionSpec, shape: Shape, _: &mut Rng) -> WeightArtifact {
            WeightArtifact::zeroed_in(spec, shape)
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

        fn practise(
            &self,
            _: &mut TrainingSession,
            _: &[EncodedSample],
            _: usize,
        ) -> Result<(), TrainError> {
            unreachable!("only grown networks practise")
        }

        fn practise_like(
            &self,
            _: &mut TrainingSession,
            _: &[EncodedSample],
            _: Practice,
        ) -> Result<(), TrainError> {
            unreachable!("only networks that learn from facts practise like that")
        }
    }

    /// Reports one failure until the given evaluation.
    struct FakeEvaluator {
        passes_at: usize,
        evaluations: Mutex<usize>,
    }

    impl EvalRunner for FakeEvaluator {
        fn evaluate(&self, _: &FunctionSpec, _: &WeightArtifact, _: &EvalSuite) -> EvalReport {
            let mut evaluations = self.evaluations.lock().unwrap();
            *evaluations += 1;
            let failure = EvalFailure {
                input: vec![1.0, 0.0],
                expected: vec![1.0],
                actual: vec![0.0],
            };
            EvalReport {
                cases: 2,
                loss: 0.5,
                failures: vec![failure; usize::from(*evaluations < self.passes_at)],
            }
        }
    }

    struct FakeStore {
        log: &'static Log,
        recorded: LabelSet,
    }

    impl ArtifactStore for FakeStore {
        fn save(
            &self,
            _: &FunctionSpec,
            _: &WeightArtifact,
            provenance: Provenance,
        ) -> Result<(), StoreError> {
            self.log.push(format!("save {}", provenance.labels));
            Ok(())
        }

        fn load(&self, _: &FunctionSpec) -> Result<Option<WeightArtifact>, StoreError> {
            Ok(None)
        }

        fn save_labels(&self, _: &FunctionSpec, labels: &LabelSet) -> Result<(), StoreError> {
            self.log.push(format!("record {}", labels.len()));
            Ok(())
        }

        fn load_labels(&self, _: &FunctionSpec) -> Result<LabelSet, StoreError> {
            Ok(self.recorded.clone())
        }

        fn note_progress(&self, _: &FunctionSpec, _: &Progress, _: bool) -> Result<(), StoreError> {
            unreachable!("only shadow mode has progress to note")
        }
    }

    fn run(
        passes_at: usize,
        recorded: LabelSet,
        valid: bool,
    ) -> (Result<CompilationOutcome, CompileError>, Vec<String>) {
        let log: &'static Log = Box::leak(Box::default());
        let service = CompilationService {
            teacher: FakeTeacher {
                log,
                next: Mutex::new(0.0),
                valid,
            },
            trainer: FakeTrainer(log),
            evaluator: FakeEvaluator {
                passes_at,
                evaluations: Mutex::new(0),
            },
            prover: BoundProver::default(),
            store: FakeStore { log, recorded },
            config: CompilationConfig {
                initial_samples: 10,
                refinement_samples: 3,
                max_rounds: 3,
                build: BuildConfig {
                    attempts: 1,
                    ..BuildConfig::default()
                },
                ..CompilationConfig::default()
            },
        };
        let case = RawCase {
            input: vec![1.0, 0.0],
            expected: vec![1.0],
        };
        let task = Task::new(SAMPLE_SPEC, [case], []).unwrap();
        let result = block_on(service.compile(&task));
        let events = log.0.lock().unwrap().clone();
        (result, events)
    }

    #[test]
    fn stores_as_soon_as_everything_passes() {
        let (result, events) = run(1, LabelSet::default(), true);
        assert_eq!(result.unwrap().rounds, 1);
        assert_eq!(events, ["synthesize 10", "record 10", "fit 10", "save 10"]);
    }

    #[test]
    fn asks_again_around_failures() {
        let (result, events) = run(3, LabelSet::default(), true);
        assert_eq!(result.unwrap().rounds, 3);
        assert_eq!(
            events[3..],
            [
                "refine 1 failure(s)",
                "record 13",
                "fit 13",
                "refine 1 failure(s)",
                "record 16",
                "fit 16",
                "save 16",
            ]
        );
    }

    #[test]
    fn recorded_labels_spare_the_teacher() {
        let mut recorded = LabelSet::default();
        recorded.insert(RawSample::new([5.0, 0.0], [1.0]));
        let (result, events) = run(1, recorded, true);
        assert_eq!(result.unwrap().labels, 1);
        assert_eq!(events, ["fit 1", "save 1"]);
    }

    #[test]
    fn gives_up_without_storing_weights() {
        let (result, events) = run(usize::MAX, LabelSet::default(), true);
        assert!(matches!(
            result,
            Err(CompileError::NotReady { rounds: 3, .. })
        ));
        assert!(!events.iter().any(|event| event.starts_with("save")));
    }

    #[test]
    fn invalid_teacher_output_stops_the_compilation() {
        let (result, events) = run(1, LabelSet::default(), false);
        assert!(matches!(result, Err(CompileError::InvalidSample(_))));
        assert_eq!(events, ["synthesize 10"]);
    }
}
