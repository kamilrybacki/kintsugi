use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use kintsugi::tuning::{BoxError, Checkpoint, FreezeError, Learner, TuningBackend, TuningTask};
use kintsugi::{SpecHash, WeightArtifact};
use pollster::block_on;

use super::building::{BuildConfig, BuildError, Builder};
use crate::domain::{LabelSet, ReplayBuffer, Rng, Task, TrainingSession};
use crate::ports::{
    ArtifactStore, EvalRunner, LawProver, ModelTrainer, Provenance, TeacherProvider,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnlineTuningConfig {
    /// Labelled live inputs the network keeps training on between freezes.
    pub replay_capacity: usize,
    /// Write live inputs and their labels to `.seams/labels/` when freezing, so that anyone can
    /// review them and reproduce the weights.
    ///
    /// Off by default: live inputs may contain things that do not belong into a repository.
    pub record_labels: bool,
    pub build: BuildConfig,
}

impl Default for OnlineTuningConfig {
    fn default() -> Self {
        Self {
            replay_capacity: 4096,
            record_labels: false,
            build: BuildConfig::default(),
        }
    }
}

/// Does the learning for `kintsugi`'s shadow mode.
///
/// The network that answers live inputs trains a little with every batch. What gets frozen is
/// trained separately, from all labels at once, so it does not depend on timing.
#[derive(Clone, Debug)]
pub struct OnlineTuningService<T, M, E, P, S> {
    shared: Arc<Shared<T, M, E, P, S>>,
}

#[derive(Debug)]
struct Shared<T, M, E, P, S> {
    teacher: T,
    trainer: M,
    evaluator: E,
    prover: P,
    store: S,
    config: OnlineTuningConfig,
    /// Everything labelled so far, by function.
    labels: Mutex<HashMap<SpecHash, LabelSet>>,
}

impl<T, M, E, P, S> OnlineTuningService<T, M, E, P, S> {
    pub fn new(
        teacher: T,
        trainer: M,
        evaluator: E,
        prover: P,
        store: S,
        config: OnlineTuningConfig,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                teacher,
                trainer,
                evaluator,
                prover,
                store,
                config,
                labels: Mutex::default(),
            }),
        }
    }
}

impl<T, M, E, P, S> Shared<T, M, E, P, S> {
    fn labels(&self) -> MutexGuard<'_, HashMap<SpecHash, LabelSet>> {
        self.labels.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T, M, E, P, S> TuningBackend for OnlineTuningService<T, M, E, P, S>
where
    T: TeacherProvider,
    M: ModelTrainer,
    E: EvalRunner,
    P: LawProver,
    S: ArtifactStore,
{
    /// Continues from frozen weights and recorded labels, if there are any.
    fn start(&self, task: TuningTask) -> Result<(Checkpoint, Box<dyn Learner>), BoxError> {
        let task = Task::new(task.spec, task.eval_suite, task.laws)?;
        let Shared {
            trainer,
            store,
            config,
            ..
        } = &*self.shared;
        let mut rng = Rng::seeded(config.build.seed ^ task.spec.hash.as_raw());
        let weights = match store.load(&task.spec)? {
            Some(weights) => weights,
            None => trainer.initialize(&task.spec, &mut rng),
        };
        let labels = store.load_labels(&task.spec)?;
        let mut replay = ReplayBuffer::new(config.replay_capacity);
        for sample in labels.samples() {
            replay.push(task.overrule(sample).encode(&task.spec)?);
        }
        self.shared.labels().insert(task.spec.hash, labels);

        let learner = OnlineLearner {
            shared: Arc::clone(&self.shared),
            task,
            session: TrainingSession::new(weights, rng),
            replay,
            samples: 0,
        };
        Ok((learner.checkpoint(), Box::new(learner)))
    }

    fn freeze(&self, task: &TuningTask) -> Result<WeightArtifact, FreezeError> {
        let failed = |error: BoxError| FreezeError::Failed(error);
        let Shared {
            trainer,
            evaluator,
            prover,
            store,
            config,
            ..
        } = &*self.shared;
        let task = Task::new(task.spec, task.eval_suite.clone(), task.laws.clone())
            .map_err(|error| failed(error.into()))?;
        let labels = self.shared.labels().get(&task.spec.hash).cloned();
        let labels = labels.filter(|labels| !labels.is_empty());
        let labels = labels.ok_or(FreezeError::NotStarted)?;
        let builder = Builder {
            trainer,
            evaluator,
            prover,
            config: config.build,
        };
        let weights = builder.build(&task, &labels).map_err(|error| match error {
            BuildError::NotReady(shortcomings) => FreezeError::NotReady {
                failed_cases: shortcomings.report.failures.len(),
                cases: shortcomings.report.cases,
                unproven_laws: shortcomings.unproven_laws,
            },
            other => failed(other.into()),
        })?;
        if config.record_labels {
            store
                .save_labels(&task.spec, &labels)
                .map_err(|error| failed(error.into()))?;
        }
        let provenance = Provenance {
            labels: labels.len(),
            eval_cases: task.suite.cases().len(),
            laws: task.laws().len(),
        };
        store
            .save(&task.spec, &weights, provenance)
            .map_err(|error| failed(error.into()))?;
        Ok(weights)
    }
}

struct OnlineLearner<T, M, E, P, S> {
    shared: Arc<Shared<T, M, E, P, S>>,
    task: Task,
    session: TrainingSession,
    replay: ReplayBuffer,
    samples: u64,
}

impl<T, M, E: EvalRunner, P, S> OnlineLearner<T, M, E, P, S> {
    fn checkpoint(&self) -> Checkpoint {
        let weights = self.session.weights.clone();
        let evaluator = &self.shared.evaluator;
        let report = evaluator.evaluate(&self.task.spec, &weights, &self.task.suite);
        Checkpoint {
            weights,
            eval_loss: report.loss,
            pass_rate: report.pass_rate(),
            samples: self.samples,
        }
    }
}

impl<T, M, E, P, S> Learner for OnlineLearner<T, M, E, P, S>
where
    T: TeacherProvider,
    M: ModelTrainer,
    E: EvalRunner,
    P: LawProver,
    S: ArtifactStore,
{
    fn learn(&mut self, inputs: &[Vec<f32>]) -> Result<Checkpoint, BoxError> {
        let spec = &self.task.spec;
        let dataset = block_on(self.shared.teacher.label(spec, inputs))?;
        dataset.encode(spec)?;
        self.samples += dataset.len() as u64;
        for sample in &dataset.samples {
            self.replay.push(self.task.overrule(sample).encode(spec)?);
        }
        let mut labels = self.shared.labels();
        labels.entry(spec.hash).or_default().extend(dataset);
        drop(labels);

        let trainer = &self.shared.trainer;
        trainer.step(&mut self.session, self.replay.samples())?;
        Ok(self.checkpoint())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{
        BoundProver, FsArtifactStore, LocalEvalRunner, MockTeacher, SimpleMlpTrainer,
    };
    use crate::domain::SAMPLE_SPEC;
    use kintsugi::domain::RawCase;
    use kintsugi::law::{Law, is};

    type Service = OnlineTuningService<
        MockTeacher,
        SimpleMlpTrainer,
        LocalEvalRunner,
        BoundProver,
        FsArtifactStore,
    >;

    fn service(teacher: MockTeacher, root: &std::path::Path, record_labels: bool) -> Service {
        OnlineTuningService::new(
            teacher,
            SimpleMlpTrainer::default(),
            LocalEvalRunner::default(),
            BoundProver::default(),
            FsArtifactStore::rooted_at(root),
            OnlineTuningConfig {
                record_labels,
                ..OnlineTuningConfig::default()
            },
        )
    }

    fn teacher() -> MockTeacher {
        MockTeacher::new(1).with_rule("overloaded", |row| {
            row.number("load") > 5.0 && !row.flag("idle")
        })
    }

    fn task() -> TuningTask {
        let case = |load: f32, idle: f32, expected: f32| RawCase {
            input: vec![load, idle],
            expected: vec![expected],
        };
        TuningTask {
            spec: SAMPLE_SPEC,
            eval_suite: vec![
                case(9.0, 0.0, 1.0),
                case(6.5, 0.0, 1.0),
                case(3.5, 0.0, 0.0),
                case(9.0, 1.0, 0.0),
                case(1.0, 1.0, 0.0),
            ],
            laws: vec![Law::when(is("idle")).returns(false).into()],
        }
    }

    fn live_inputs(count: usize) -> Vec<Vec<f32>> {
        let mut rng = Rng::seeded(3);
        (0..count)
            .map(|_| vec![rng.between(0.0, 10.0), f32::from(rng.unit() < 0.5)])
            .collect()
    }

    #[test]
    fn improves_with_live_inputs_and_resumes_from_what_was_frozen() {
        let dir = tempfile::tempdir().unwrap();
        let running = service(teacher(), dir.path(), true);
        let (initial, mut learner) = running.start(task()).unwrap();
        assert_eq!(initial.samples, 0);
        let mut latest = initial.clone();
        for input in live_inputs(200) {
            latest = learner.learn(&[input]).unwrap();
        }
        assert_eq!(latest.samples, 200);
        assert_eq!(latest.pass_rate, 1.0);
        assert!(latest.eval_loss < initial.eval_loss / 5.0);

        let frozen = running.freeze(&task()).unwrap();
        let restarted = service(teacher(), dir.path(), true);
        let (resumed, _learner) = restarted.start(task()).unwrap();
        assert_eq!(resumed.weights, frozen);
        // The recorded labels alone are enough to arrive at the same weights again.
        assert_eq!(restarted.freeze(&task()).unwrap(), frozen);
    }

    #[test]
    fn frozen_weights_do_not_depend_on_pace_or_order() {
        let freeze = |inputs: Vec<Vec<f32>>, batch: usize| {
            let dir = tempfile::tempdir().unwrap();
            let service = service(teacher(), dir.path(), false);
            let (_, mut learner) = service.start(task()).unwrap();
            for inputs in inputs.chunks(batch) {
                learner.learn(inputs).unwrap();
            }
            assert!(!dir.path().join(".seams/labels").exists());
            service.freeze(&task()).unwrap()
        };
        let mut backwards = live_inputs(150);
        backwards.reverse();
        assert_eq!(freeze(live_inputs(150), 1), freeze(backwards, 32));
    }

    #[test]
    fn too_few_labels_are_not_enough_to_freeze() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(teacher(), dir.path(), true);
        let (_, mut learner) = service.start(task()).unwrap();
        let error = service.freeze(&task()).unwrap_err();
        assert!(matches!(error, FreezeError::NotStarted), "{error}");

        learner.learn(&[vec![1.0, 0.0]]).unwrap();
        let error = service.freeze(&task()).unwrap_err();
        assert!(matches!(error, FreezeError::NotReady { .. }), "{error}");
        assert!(!dir.path().join("kintsugi.lock").exists());
    }

    #[test]
    fn a_failing_teacher_teaches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(MockTeacher::new(1), dir.path(), true);
        let (_, mut learner) = service.start(task()).unwrap();
        let error = learner.learn(&[vec![1.0, 0.0]]).err().unwrap();
        assert!(error.to_string().contains("no rule for `overloaded`"));
    }

    #[test]
    fn nonsensical_tasks_are_refused_at_the_start() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(teacher(), dir.path(), true);
        let mut empty = task();
        empty.eval_suite.clear();
        assert!(service.start(empty).is_err());
        let mut typo = task();
        typo.laws = vec![Law::when(is("idel")).returns(false).into()];
        let error = service.start(typo).err().unwrap().to_string();
        assert!(error.contains("no input called `idel`"), "{error}");
    }
}
