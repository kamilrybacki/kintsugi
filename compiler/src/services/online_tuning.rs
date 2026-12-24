use std::sync::Arc;

use kintsugi::FunctionSpec;
use kintsugi::tuning::{BoxError, Checkpoint, Learner, TuningBackend, TuningTask};
use pollster::block_on;

use crate::domain::{EvalSuite, ReplayBuffer, Rng, TrainingSession};
use crate::ports::{ArtifactStore, EvalRunner, ModelTrainer, TeacherProvider};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OnlineTuningConfig {
    /// Labelled live inputs to keep training on.
    pub replay_capacity: usize,
    pub seed: u64,
}

impl Default for OnlineTuningConfig {
    fn default() -> Self {
        Self {
            replay_capacity: 4096,
            seed: 0,
        }
    }
}

/// Does the learning for `kintsugi`'s shadow mode: label, train a little, evaluate, repeat.
#[derive(Clone, Debug)]
pub struct OnlineTuningService<T, M, E, S> {
    ports: Arc<Ports<T, M, E, S>>,
    config: OnlineTuningConfig,
}

#[derive(Debug)]
struct Ports<T, M, E, S> {
    teacher: T,
    trainer: M,
    evaluator: E,
    store: S,
}

impl<T, M, E, S> OnlineTuningService<T, M, E, S> {
    pub fn new(teacher: T, trainer: M, evaluator: E, store: S, config: OnlineTuningConfig) -> Self {
        let ports = Arc::new(Ports {
            teacher,
            trainer,
            evaluator,
            store,
        });
        Self { ports, config }
    }
}

impl<T, M, E, S> TuningBackend for OnlineTuningService<T, M, E, S>
where
    T: TeacherProvider,
    M: ModelTrainer,
    E: EvalRunner,
    S: ArtifactStore,
{
    /// Continues from the frozen weights if there are any, and from random ones otherwise.
    fn start(&self, task: TuningTask) -> Result<(Checkpoint, Box<dyn Learner>), BoxError> {
        let spec = task.spec;
        let suite = EvalSuite::new(&spec, task.eval_suite)?;
        let mut rng = Rng::seeded(self.config.seed ^ spec.hash.as_raw());
        let weights = match self.ports.store.load(&spec)? {
            Some(weights) => weights,
            None => self.ports.trainer.initialize(&spec, &mut rng),
        };
        let learner = OnlineLearner {
            ports: Arc::clone(&self.ports),
            spec,
            suite,
            session: TrainingSession::new(weights, rng),
            replay: ReplayBuffer::new(self.config.replay_capacity),
            samples: 0,
        };
        Ok((learner.checkpoint(), Box::new(learner)))
    }

    fn persist(&self, spec: &FunctionSpec, checkpoint: &Checkpoint) -> Result<(), BoxError> {
        self.ports.store.save(
            spec,
            &checkpoint.weights,
            checkpoint.eval_loss,
            checkpoint.pass_rate,
        )?;
        Ok(())
    }
}

struct OnlineLearner<T, M, E, S> {
    ports: Arc<Ports<T, M, E, S>>,
    spec: FunctionSpec,
    suite: EvalSuite,
    session: TrainingSession,
    replay: ReplayBuffer,
    samples: u64,
}

impl<T, M, E, S> OnlineLearner<T, M, E, S>
where
    E: EvalRunner,
{
    fn checkpoint(&self) -> Checkpoint {
        let weights = self.session.weights.clone();
        let report = self
            .ports
            .evaluator
            .evaluate(&self.spec, &weights, &self.suite);
        Checkpoint {
            weights,
            eval_loss: report.loss,
            pass_rate: report.pass_rate(),
            latency: report.latency,
            samples: self.samples,
        }
    }
}

impl<T, M, E, S> Learner for OnlineLearner<T, M, E, S>
where
    T: TeacherProvider,
    M: ModelTrainer,
    E: EvalRunner,
    S: ArtifactStore,
{
    fn learn(&mut self, inputs: &[Vec<f32>]) -> Result<Checkpoint, BoxError> {
        let labelled = block_on(self.ports.teacher.label(&self.spec, inputs))?;
        let labelled = labelled.encode(&self.spec)?;
        self.samples += labelled.len() as u64;
        for sample in labelled {
            self.replay.push(sample);
        }
        self.ports
            .trainer
            .step(&mut self.session, self.replay.samples())?;
        Ok(self.checkpoint())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{FsArtifactStore, LocalEvalRunner, MockTeacher, SimpleMlpTrainer};
    use crate::domain::SAMPLE_SPEC;
    use kintsugi::domain::RawCase;

    fn service(
        teacher: MockTeacher,
        root: &std::path::Path,
    ) -> OnlineTuningService<MockTeacher, SimpleMlpTrainer, LocalEvalRunner, FsArtifactStore> {
        OnlineTuningService::new(
            teacher,
            SimpleMlpTrainer::default(),
            LocalEvalRunner::default(),
            FsArtifactStore::rooted_at(root),
            OnlineTuningConfig::default(),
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
        }
    }

    fn live_input(rng: &mut Rng) -> Vec<f32> {
        vec![rng.between(0.0, 10.0), f32::from(rng.unit() < 0.5)]
    }

    #[test]
    fn improves_with_live_inputs_and_resumes_from_what_was_persisted() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(teacher(), dir.path());
        let (initial, mut learner) = service.start(task()).unwrap();
        assert_eq!(initial.samples, 0);

        let mut rng = Rng::seeded(3);
        let mut latest = initial.clone();
        for _ in 0..200 {
            latest = learner.learn(&[live_input(&mut rng)]).unwrap();
        }
        assert_eq!(latest.samples, 200);
        assert_eq!(latest.pass_rate, 1.0);
        assert!(latest.eval_loss < initial.eval_loss / 5.0);

        service.persist(&SAMPLE_SPEC, &latest).unwrap();
        let (resumed, _) = service.start(task()).unwrap();
        assert_eq!(resumed.weights, latest.weights);
    }

    #[test]
    fn a_failing_teacher_teaches_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(MockTeacher::new(1), dir.path());
        let (_, mut learner) = service.start(task()).unwrap();
        let error = learner.learn(&[vec![1.0, 0.0]]).unwrap_err();
        assert!(error.to_string().contains("no rule for `overloaded`"));
    }

    #[test]
    fn an_empty_eval_suite_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mut task = task();
        task.eval_suite.clear();
        assert!(service(teacher(), dir.path()).start(task).is_err());
    }
}
