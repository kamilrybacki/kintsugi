use nemalite::WeightArtifact;
use nemalite::domain::Hidden;

use super::growing::{Generation, Grower, GrowthConfig};
use crate::domain::{
    EncodedSample, EvalReport, LabelSet, LockedError, RawSample, Region, Rng, SampleError, Task,
    TrainingSession, losses, seal,
};
use crate::ports::{EvalRunner, LawProver, ModelTrainer, TrainError, Verdict};

/// Shapes to try per attempt of a network that found its own.
const CANDIDATES: usize = 4;

/// How hard to try before calling the labels insufficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildConfig {
    /// Fresh starts from different random weights.
    pub attempts: u64,
    /// Rounds of learning from counterexamples per attempt.
    pub law_rounds: usize,
    pub seed: u64,
    /// How networks of `hidden = auto` find their shape.
    pub growth: GrowthConfig,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            attempts: 3,
            law_rounds: 10,
            seed: 0,
            growth: GrowthConfig::default(),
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
    #[error(transparent)]
    Locked(#[from] LockedError),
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
/// A pure function: the same task, labels and config yield the same weights, byte for byte. If the
/// function is sealed, the key of this process has a say as well.
#[derive(Debug)]
pub struct Builder<'a, M, E, P> {
    pub trainer: &'a M,
    pub evaluator: &'a E,
    pub prover: &'a P,
    pub config: BuildConfig,
}

impl<M: ModelTrainer, E: EvalRunner, P: LawProver> Builder<'_, M, E, P> {
    pub fn build(&self, task: &Task, labels: &LabelSet) -> Result<WeightArtifact, BuildError> {
        self.build_watched(task, labels, &mut |_| {})
    }

    /// Like [`build`](Self::build), and tells `watch` how a network of `hidden = auto` evolves.
    pub fn build_watched(
        &self,
        task: &Task,
        labels: &LabelSet,
        watch: &mut dyn FnMut(Generation),
    ) -> Result<WeightArtifact, BuildError> {
        let spec = &task.spec;
        let samples = labels
            .samples()
            .map(|sample| task.overrule(sample).encode(spec))
            .collect::<Result<Vec<_>, _>>()?;
        let secret = seal::seed(spec)?;
        let mut best = None;
        for attempt in 0..self.config.attempts.max(1) {
            let seed = self.config.seed ^ secret ^ spec.hash.as_raw() ^ (attempt << 32);
            let found = match spec.hidden {
                Hidden::Neurons(_) => self.attempt(task, samples.clone(), seed, &mut best)?,
                Hidden::Grown => self.evolve(task, &samples, seed, &mut best, watch)?,
            };
            if let Some(weights) = found {
                return Ok(weights);
            }
        }
        Err(BuildError::NotReady(best.expect("there was an attempt")))
    }

    /// Trains, looks for inputs that break a law, adds them to the training set, and repeats.
    fn attempt(
        &self,
        task: &Task,
        mut samples: Vec<EncodedSample>,
        seed: u64,
        best: &mut Option<Shortcomings>,
    ) -> Result<Option<WeightArtifact>, BuildError> {
        let labels = samples.len();
        self.teach_laws(task, &mut samples, labels, seed, best, |samples| {
            let mut rng = Rng::seeded(seed);
            let weights = self.trainer.initialize(&task.spec, &mut rng);
            let mut session = TrainingSession::new(weights, rng);
            self.trainer.fit(&mut session, samples)?;
            Ok(session.weights)
        })
    }

    /// Lets the network find its shape first, with the laws hunting for its weak spots from the
    /// beginning. If the shape is still too small for the laws and the eval cases, the next bigger ones
    /// have a try.
    fn evolve(
        &self,
        task: &Task,
        labels: &[EncodedSample],
        seed: u64,
        best: &mut Option<Shortcomings>,
        watch: &mut dyn FnMut(Generation),
    ) -> Result<Option<WeightArtifact>, BuildError> {
        let grower = Grower {
            trainer: self.trainer,
            config: self.config.growth,
        };
        let mut samples = labels.to_vec();
        let mut hunts = 0;
        let mut hunt = |weights: &WeightArtifact| {
            hunts += 1;
            let found = self.breaks(task, weights, labels.len(), seed ^ hunts);
            // Should there be an error, it comes up again when the network learns the laws for good.
            let (_, examples) = found.unwrap_or_default();
            samples.extend(examples.iter().cloned());
            examples
        };
        let growth = grower.grow(&task.spec, labels, seed, &mut hunt, watch)?;

        // Laws that ask too much of a network make it forget other things. Then it does worse on labels
        // that it has seen than it used to do on labels that it hadn't.
        let acceptable = 1.05 * growth.front[growth.choice].loss;
        let mut fallback: Option<(f64, WeightArtifact)> = None;
        for grown in growth
            .front
            .into_iter()
            .skip(growth.choice)
            .take(CANDIDATES)
        {
            // Until now it has not seen the labels it was graded on.
            let mut session = TrainingSession::new(grown.weights, Rng::seeded(seed));
            let mut samples = samples.clone();
            let found =
                self.teach_laws(task, &mut samples, labels.len(), seed, best, |samples| {
                    let updates = self.config.growth.updates(samples.len());
                    self.trainer.practise(&mut session, samples, updates)?;
                    Ok(session.weights.clone())
                })?;
            let Some(weights) = found else { continue };
            let loss = mean_loss(&weights, labels);
            if loss <= acceptable {
                return Ok(Some(weights));
            }
            if (fallback.as_ref()).is_none_or(|(lowest, _)| loss < *lowest) {
                fallback = Some((loss, weights));
            }
        }
        Ok(fallback.map(|(_, weights)| weights))
    }

    /// Trains until every law holds. What a law was broken by joins the samples.
    ///
    /// Returns weights only if they pass every eval case too. Otherwise `best` keeps what was missing.
    fn teach_laws(
        &self,
        task: &Task,
        samples: &mut Vec<EncodedSample>,
        labels: usize,
        seed: u64,
        best: &mut Option<Shortcomings>,
        mut train: impl FnMut(&[EncodedSample]) -> Result<WeightArtifact, TrainError>,
    ) -> Result<Option<WeightArtifact>, BuildError> {
        for round in 0.. {
            let weights = train(samples)?;
            let (unproven_laws, examples) = self.breaks(task, &weights, labels, seed ^ round)?;
            if examples.is_empty() || round >= self.config.law_rounds as u64 {
                let report = self.evaluator.evaluate(&task.spec, &weights, &task.suite);
                if unproven_laws.is_empty() && report.is_perfect() {
                    return Ok(Some(weights));
                }
                let new = Shortcomings {
                    report,
                    unproven_laws,
                };
                let badness = |s: &Shortcomings| (s.report.failures.len(), s.unproven_laws.len());
                if (best.as_ref()).is_none_or(|best| badness(&new) < badness(best)) {
                    *best = Some(new);
                }
                return Ok(None);
            }
            samples.extend(examples);
        }
        unreachable!("there is a last round")
    }

    /// Laws these weights break or can't be proven to keep, and examples of what they should have
    /// said there.
    fn breaks(
        &self,
        task: &Task,
        weights: &WeightArtifact,
        labels: usize,
        seed: u64,
    ) -> Result<(Vec<String>, Vec<EncodedSample>), SampleError> {
        let spec = &task.spec;
        // Enough of them to matter next to everything else.
        let examples_per_break = (labels / 20).max(8);
        let mut unproven_laws = Vec::new();
        let mut examples = Vec::new();
        for (law, region) in task.laws() {
            let (input, problem) = match self.prover.prove(spec, weights, law, region) {
                Verdict::Proven => continue,
                Verdict::Broken { input } => (input, "does not hold"),
                Verdict::Undecided { input } => (input, "could not be proven"),
                Verdict::Rejected { reason } => {
                    unproven_laws.push(format!("`{law}`: {reason}"));
                    continue;
                }
            };
            unproven_laws.push(format!("`{law}` {problem} for {input:?}"));
            let mut rng = Rng::seeded(seed);
            let nearby = (1..examples_per_break).map(|_| nearby(task, region, &input, &mut rng));
            let inputs = std::iter::once(input.clone()).chain(nearby);
            for input in inputs {
                examples.push(RawSample::new(input, law.expected.clone()).encode(spec)?);
            }
        }
        Ok((unproven_laws, examples))
    }
}

fn mean_loss(weights: &WeightArtifact, samples: &[EncodedSample]) -> f64 {
    let losses = losses(weights, samples);
    losses.iter().copied().map(f64::from).sum::<f64>() / samples.len() as f64
}

/// Another input the same law applies to, close to `input`.
fn nearby(task: &Task, region: &Region, input: &[f32], rng: &mut Rng) -> Vec<f32> {
    use nemalite::domain::FeatureKind;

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
    use nemalite::FunctionSpec;
    use nemalite::domain::RawCase;
    use nemalite::law::{Law, at_least, is, is_not};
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
        task_with(SPEC.hidden)
    }

    fn task_with(hidden: Hidden) -> Task {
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
        Task::new(FunctionSpec { hidden, ..SPEC }, cases, laws).unwrap()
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

    #[test]
    fn laws_hold_for_networks_that_found_their_own_shape() {
        let prover = BoundProver::default();
        let task = task_with(Hidden::Grown);
        for seed in 0..5 {
            let labels = labels(seed, 60);
            let weights = build(&task, &labels).unwrap();
            for (law, region) in task.laws() {
                let verdict = prover.prove(&task.spec, &weights, law, region);
                assert_eq!(verdict, Verdict::Proven, "seed {seed}: {law}");
            }
        }
    }

    #[test]
    fn growing_can_be_watched() {
        let mut generations = Vec::new();
        let builder = Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        };
        let (task, labels) = (task_with(Hidden::Grown), labels(1, 200));
        let watched = builder
            .build_watched(&task, &labels, &mut |generation| {
                generations.push(generation);
            })
            .unwrap();
        assert_eq!(watched, build(&task, &labels).unwrap());
        assert!(generations.len() > 2);
        for (number, generation) in generations.iter().enumerate() {
            assert_eq!(generation.number, number);
        }
        // Nothing to watch where the size is given.
        let mut count = 0;
        let fixed = task_with(Hidden::Neurons(8));
        (builder.build_watched(&fixed, &labels, &mut |_| count += 1)).unwrap();
        assert_eq!(count, 0);
    }
}
