use kintsugi::WeightArtifact;

use crate::domain::{
    EvalReport, LabelSet, RawSample, Region, Rng, SampleError, Task, TrainingSession,
};
use crate::ports::{EvalRunner, LawProver, ModelTrainer, TrainError, Verdict};

/// How hard to try before calling the labels insufficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildConfig {
    /// Fresh starts from different random weights.
    pub attempts: u64,
    /// Rounds of learning from counterexamples per attempt.
    pub law_rounds: usize,
    pub seed: u64,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            attempts: 3,
            law_rounds: 10,
            seed: 0,
        }
    }
}

/// Why no weights came out.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum BuildError {
    #[error(transparent)]
    Train(#[from] TrainError),
    #[error("invalid label: {0}")]
    InvalidLabel(#[from] SampleError),
    #[error("{0}")]
    NotReady(Shortcomings),
}

/// What the best attempt still got wrong.
#[derive(Clone, Debug, PartialEq)]
pub struct Shortcomings {
    pub report: EvalReport,
    /// Laws that could not be proven, with the reason.
    pub unproven_laws: Vec<String>,
}

impl std::fmt::Display for Shortcomings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (failed, cases) = (self.report.failures.len(), self.report.cases);
        write!(f, "{failed} of {cases} eval cases fail")?;
        for law in &self.unproven_laws {
            write!(f, "; {law}")?;
        }
        Ok(())
    }
}

/// Turns labels into weights that pass every eval case and obey every law.
///
/// A pure function: the same task, labels and config yield the same weights, byte for byte.
#[derive(Debug)]
pub struct Builder<'a, M, E, P> {
    pub trainer: &'a M,
    pub evaluator: &'a E,
    pub prover: &'a P,
    pub config: BuildConfig,
}

impl<M: ModelTrainer, E: EvalRunner, P: LawProver> Builder<'_, M, E, P> {
    pub fn build(&self, task: &Task, labels: &LabelSet) -> Result<WeightArtifact, BuildError> {
        let mut best: Option<Shortcomings> = None;
        for attempt in 0..self.config.attempts.max(1) {
            let seed = self.config.seed ^ task.spec.hash.as_raw() ^ (attempt << 32);
            let shortcomings = match self.attempt(task, labels, seed)? {
                Ok(weights) => return Ok(weights),
                Err(shortcomings) => shortcomings,
            };
            let badness = |s: &Shortcomings| (s.report.failures.len(), s.unproven_laws.len());
            if best
                .as_ref()
                .is_none_or(|best| badness(&shortcomings) < badness(best))
            {
                best = Some(shortcomings);
            }
        }
        Err(BuildError::NotReady(best.expect("there was an attempt")))
    }

    /// Trains, looks for inputs that break a law, adds them to the training set, and repeats.
    fn attempt(
        &self,
        task: &Task,
        labels: &LabelSet,
        seed: u64,
    ) -> Result<Result<WeightArtifact, Shortcomings>, BuildError> {
        let spec = &task.spec;
        let mut samples = labels
            .samples()
            .map(|sample| task.overrule(sample).encode(spec))
            .collect::<Result<Vec<_>, _>>()?;
        // Enough of them to matter next to everything else.
        let examples_per_break = (labels.len() / 20).max(8);

        let mut round = 0;
        loop {
            let mut rng = Rng::seeded(seed);
            let weights = self.trainer.initialize(spec, &mut rng);
            let mut session = TrainingSession::new(weights, rng);
            self.trainer.fit(&mut session, &samples)?;
            let weights = session.weights;

            let mut unproven_laws = Vec::new();
            let mut examples = Vec::new();
            for (law, region) in task.laws() {
                let (input, problem) = match self.prover.prove(spec, &weights, law, region) {
                    Verdict::Proven => continue,
                    Verdict::Broken { input } => (input, "does not hold"),
                    Verdict::Undecided { input } => (input, "could not be proven"),
                    Verdict::Rejected { reason } => {
                        unproven_laws.push(format!("`{law}`: {reason}"));
                        continue;
                    }
                };
                unproven_laws.push(format!("`{law}` {problem} for {input:?}"));
                let mut rng = Rng::seeded(seed ^ round as u64);
                examples.push(RawSample::new(input.clone(), law.expected.clone()));
                examples.extend((1..examples_per_break).map(|_| {
                    let nearby = nearby(task, region, &input, &mut rng);
                    RawSample::new(nearby, law.expected.clone())
                }));
            }

            if examples.is_empty() || round >= self.config.law_rounds {
                let report = self.evaluator.evaluate(spec, &weights, &task.suite);
                if unproven_laws.is_empty() && report.is_perfect() {
                    return Ok(Ok(weights));
                }
                return Ok(Err(Shortcomings {
                    report,
                    unproven_laws,
                }));
            }
            for example in examples {
                samples.push(example.encode(spec)?);
            }
            round += 1;
        }
    }
}

/// Another input the same law applies to, close to `input`.
fn nearby(task: &Task, region: &Region, input: &[f32], rng: &mut Rng) -> Vec<f32> {
    use kintsugi::domain::FeatureKind;

    (task.spec.inputs.iter().zip(input).enumerate())
        .map(|(slot, (feature, &value))| {
            let (low, high) = (region.low[slot], region.high[slot]);
            if low == high {
                return value;
            }
            if feature.kind == FeatureKind::Flag {
                return if rng.unit() < 0.1 { 1.0 - value } else { value };
            }
            let reach = 0.05 * (high - low);
            let moved = feature.normalize(value) + rng.between(-reach, reach);
            feature.denormalize(moved.clamp(low, high))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{BoundProver, LocalEvalRunner, MockTeacher, SimpleMlpTrainer};
    use crate::domain::SAMPLE_SPEC as SPEC;
    use crate::ports::TeacherProvider;
    use kintsugi::domain::RawCase;
    use kintsugi::law::{Law, at_least, is, is_not};
    use pollster::block_on;

    fn build(task: &Task, labels: &LabelSet) -> Result<WeightArtifact, BuildError> {
        Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        }
        .build(task, labels)
    }

    fn task() -> Task {
        let case = |load: f32, idle: f32, expected: f32| RawCase {
            input: vec![load, idle],
            expected: vec![expected],
        };
        let cases = [
            case(9.0, 0.0, 1.0),
            case(1.0, 0.0, 0.0),
            case(9.0, 1.0, 0.0),
        ];
        let laws = [
            Law::when(is("idle")).returns(false).into(),
            Law::when(at_least("load", 7.0))
                .and(is_not("idle"))
                .returns(true)
                .into(),
        ];
        Task::new(SPEC, cases, laws).unwrap()
    }

    fn labels(seed: u64, count: usize) -> LabelSet {
        let teacher = MockTeacher::new(seed).with_rule("overloaded", |row| {
            row.number("load") > 5.0 && !row.flag("idle")
        });
        let mut labels = LabelSet::default();
        labels.extend(block_on(teacher.synthesize_dataset(&SPEC, count)).unwrap());
        labels
    }

    #[test]
    fn laws_hold_whatever_the_labels_look_like() {
        let prover = BoundProver::default();
        for seed in 0..40 {
            // Few labels leave plenty of room for mistakes.
            let weights = build(&task(), &labels(seed, 60)).unwrap();
            for (law, region) in task().laws() {
                let verdict = prover.prove(&SPEC, &weights, law, region);
                assert_eq!(verdict, Verdict::Proven, "seed {seed}: {law}");
            }
        }
    }

    #[test]
    fn laws_win_against_a_teacher_that_is_wrong() {
        let mut labels = labels(1, 200);
        // Claims the opposite of the first law, over and over.
        for step in 0..100 {
            labels.insert(RawSample::new([step as f32 / 10.0, 1.0], [1.0]));
        }
        assert!(build(&task(), &labels).is_ok());
    }

    #[test]
    fn useless_labels_are_reported() {
        let mut labels = LabelSet::default();
        for step in 0..50 {
            labels.insert(RawSample::new([step as f32 / 5.0, 0.0], [0.0]));
        }
        let mut task = task();
        task = Task::new(
            SPEC,
            [task.suite.cases()[0].0.clone()].map(|s| RawCase {
                input: s.input,
                expected: s.target,
            }),
            [],
        )
        .unwrap();
        let error = build(&task, &labels).unwrap_err();
        assert_eq!(error.to_string(), "1 of 1 eval cases fail");
        assert!(matches!(
            build(&task, &LabelSet::default()),
            Err(BuildError::Train(TrainError::NoData))
        ));
    }
}
