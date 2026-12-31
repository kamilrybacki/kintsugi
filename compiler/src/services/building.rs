use nemalite::WeightArtifact;
use nemalite::domain::{Activation, FunctionSpec, Hidden, RawGoal, RawLaw, Shape};

use super::balancing::{Balanced, Balancer, Mistakes};
use super::growing::{Generation, Grower, GrowthConfig, Split};
use super::learning::{Apprentice, Habits};
use super::masters::{ENOUGH, EXAM_FOLDS, FOLDS, Lessons};
use super::weighing::{Attention, Weigher};
use crate::domain::{
    EncodedSample, EvalReport, LabelSet, Layers, LockedError, Measured, Mutation, Origins,
    RawSample, Region, Rng, SampleError, Task, TrainingSession, losses, measured::size_of,
};
use crate::ports::{EvalRunner, LawProver, ModelTrainer, TrainError, Verdict};

/// Neurons of the networks that find out what has to be at stake before one grows.
const SCOUT: usize = 16;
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
    /// Goals whose limits were missed, and by how much.
    pub unmet_goals: Vec<String>,
}

/// Weights that are ready to ship.
#[derive(Clone, Debug, PartialEq)]
pub struct Built {
    pub weights: WeightArtifact,
    /// What networks like this one make of labels that they haven't seen.
    pub goals: Vec<Measured>,
    /// What the goals cost, if there are any and the function returns flags.
    pub mistakes: Option<Mistakes>,
    /// How much feedback counts, if there is any next to other labels.
    pub attention: Option<Attention>,
    /// How it learned, if it learned from facts.
    pub habits: Option<Habits>,
}

/// What earlier builds of the same function have found out, so that not all of it has to be found again.
#[derive(Clone, Copy, Debug)]
pub(super) struct Experience<'a> {
    pub habits: Option<Habits>,
    /// Whether to look for better ones, starting from these.
    pub adapts: bool,
    /// Whether there is time to ask [masters](super::masters), which takes ten times as long as
    /// everything else.
    pub asks_masters: bool,
    pub attention: Option<Attention>,
    /// The network that the new one takes over from.
    pub network: Option<&'a WeightArtifact>,
}

impl Experience<'_> {
    pub(super) const fn none() -> Self {
        Self {
            habits: None,
            adapts: true,
            asks_masters: true,
            attention: None,
            network: None,
        }
    }
}

impl std::fmt::Display for Shortcomings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (failed, cases) = (self.report.failures.len(), self.report.cases);
        write!(f, "{failed} of {cases} eval cases fail")?;
        for problem in self.unproven_laws.iter().chain(&self.unmet_goals) {
            write!(f, "; {problem}")?;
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
        let built = self.build_watched(task, labels, &mut |_| {})?;
        Ok(built.weights)
    }

    /// Like [`build`](Self::build), but also says what became of the goals, and tells `watch` how a
    /// network of `hidden = auto` evolves.
    pub fn build_watched(
        &self,
        task: &Task,
        labels: &LabelSet,
        watch: &mut dyn FnMut(Generation),
    ) -> Result<Built, BuildError> {
        self.build_with(Experience::none(), task, labels, watch)
    }

    pub(super) fn build_with(
        &self,
        known: Experience<'_>,
        task: &Task,
        labels: &LabelSet,
        watch: &mut dyn FnMut(Generation),
    ) -> Result<Built, BuildError> {
        let spec = &task.spec;
        let raw: Vec<_> = labels.samples().map(|one| task.overrule(one)).collect();
        let samples =
            (raw.iter().map(|sample| sample.encode(spec))).collect::<Result<Vec<_>, _>>()?;
        let seed = self.seed(spec)?;
        let weigher = Weigher::new(task, &raw, &samples);
        let mut habits = known.habits.unwrap_or(Habits::first(spec));
        let attention = match known.attention {
            Some(attention) => Some(weigher.renewed(attention)),
            None => weigher.attention(&self.config.growth, seed, &mut |lessons| {
                self.try_out(task, lessons, habits, seed)
            })?,
        };
        let has_facts = weigher.facts() > 0;
        let samples = weigher.weighed(attention.as_ref());
        let mut masters = None;
        if has_facts && known.adapts && task.goals().is_empty() {
            if known.asks_masters && weigher.facts() >= ENOUGH {
                masters = self.ask_masters(task, &samples, FOLDS, seed)?;
            }
            match &masters {
                Some(lessons) if spec.hidden == Hidden::Grown => {
                    habits = self.smallest_that_understands(task, lessons, habits, seed)?;
                }
                Some(_) => {}
                None => habits = self.adapt(task, &weigher, attention.as_ref(), habits, seed)?,
            }
        }
        let say = weigher.say(attention.as_ref());
        // Whoever wants to be small has to look for the smallest network that will do.
        let learns_from_masters = !task.goals().is_empty()
            && known.asks_masters
            && weigher.facts() >= 2 * ENOUGH
            && !task.goals().iter().any(RawGoal::is_about_size);
        let mut best = None;
        for attempt in 0..self.config.attempts.max(1) {
            let seed = seed ^ (attempt << 32);
            // If an eval case fails, it may be the masters who are wrong. Then it's no use to ask them again.
            if attempt > 0 && masters.is_some() {
                masters = self.ask_masters(task, &samples, FOLDS, seed)?;
            }
            let found = match spec.hidden {
                _ if learns_from_masters => {
                    self.pursue_like_masters(task, &raw, &samples, &say, seed, &mut best)?
                }
                _ if !task.goals().is_empty() => {
                    self.pursue(task, &raw, &samples, &say, seed, &mut best, watch)?
                }
                _ if has_facts => {
                    // If it can't do what the laws and the eval cases ask for, it may be too small.
                    let habits = match spec.hidden {
                        Hidden::Neurons(_) => habits,
                        Hidden::Grown => habits.wider(1 << attempt),
                    };
                    if let Some(lessons) = &masters {
                        self.attempt_like_masters(task, lessons, habits, seed, &mut best)?
                    } else {
                        self.attempt(
                            task,
                            samples.clone(),
                            Some((habits, known.network.filter(|_| attempt == 0))),
                            seed,
                            &mut best,
                            &Wishes::NONE,
                        )?
                    }
                    .map(|weights| Built {
                        habits: Some(habits),
                        ..without_goals(weights)
                    })
                }
                Hidden::Neurons(_) => self
                    .attempt(task, samples.clone(), None, seed, &mut best, &Wishes::NONE)?
                    .map(without_goals),
                Hidden::Grown => self
                    .evolve(task, &samples, seed, &mut best, watch)?
                    .map(without_goals),
            };
            if let Some(built) = found {
                return Ok(Built { attention, ..built });
            }
        }
        Err(BuildError::NotReady(best.expect("there was an attempt")))
    }

    pub(super) fn seed(&self, spec: &FunctionSpec) -> Result<u64, LockedError> {
        Ok(self.config.seed ^ self.trainer.secret(spec)? ^ spec.hash.as_raw())
    }

    /// Quickly trains a network that only has to find something out. If the function looks for its own
    /// shape, it's about as big as most networks turn out to be.
    fn scout(
        &self,
        task: &Task,
        lessons: &[EncodedSample],
        seed: u64,
        config: &GrowthConfig,
    ) -> Result<WeightArtifact, TrainError> {
        let mut rng = Rng::seeded(seed);
        if task.spec.hidden == Hidden::Grown {
            let shape = Shape::new(task.spec.inputs.len(), SCOUT, task.spec.outputs.len());
            let weights = self.trainer.initialize_in(&task.spec, shape, &mut rng);
            let mut session = TrainingSession::new(weights, rng);
            let updates = config.updates(lessons.len());
            self.trainer.practise(&mut session, lessons, updates)?;
            return Ok(session.weights);
        }
        let weights = self.trainer.initialize(&task.spec, &mut rng);
        let mut session = TrainingSession::new(weights, rng);
        self.trainer.fit(&mut session, lessons)?;
        Ok(session.weights)
    }

    /// Trains, looks for inputs that break a law, adds them to the training set, and repeats.
    fn attempt(
        &self,
        task: &Task,
        mut samples: Vec<EncodedSample>,
        habits: Option<(Habits, Option<&WeightArtifact>)>,
        seed: u64,
        best: &mut Option<Shortcomings>,
        wishes: &Wishes<'_>,
    ) -> Result<Option<WeightArtifact>, BuildError> {
        let labels = samples.len();
        let rounds = self.config.law_rounds as u64;
        if let Some((habits, before)) = habits {
            // What really happens is never as tidy as what a teacher says. Whoever wants to get all of it
            // right learns the noise by heart, so this one stops in time.
            let mut apprentice =
                Apprentice::new(self.trainer, task, &samples, habits, seed).taking_over(before);
            let train = |samples: &[_]| apprentice.practise(samples);
            return self.teach_laws(
                task,
                &mut samples,
                labels,
                seed,
                rounds,
                best,
                wishes,
                train,
            );
        }
        self.teach_laws(
            task,
            &mut samples,
            labels,
            seed,
            rounds,
            best,
            wishes,
            |samples| {
                let mut rng = Rng::seeded(seed);
                let weights = self.trainer.initialize(&task.spec, &mut rng);
                let mut session = TrainingSession::new(weights, rng);
                self.trainer.fit(&mut session, samples)?;
                Ok(session.weights)
            },
        )
    }

    /// The same for a network that learns from what the masters have written down.
    fn attempt_like_masters(
        &self,
        task: &Task,
        lessons: &Lessons,
        habits: Habits,
        seed: u64,
        best: &mut Option<Shortcomings>,
    ) -> Result<Option<WeightArtifact>, BuildError> {
        let mut samples = lessons.samples.clone();
        let labels = samples.len();
        let mut pupil =
            Apprentice::with_cuts(self.trainer, task, &samples, &lessons.cuts, habits, seed);
        let train = |samples: &[_]| pupil.listen(samples, 1);
        let wishes = &Wishes::NONE;
        let rounds = self.rounds_for_masters(task);
        self.teach_laws(
            task,
            &mut samples,
            labels,
            seed,
            rounds,
            best,
            wishes,
            train,
        )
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
            let weights = filled(&grown.weights, labels, seed);
            let mut session = TrainingSession::new(weights, Rng::seeded(seed));
            let mut samples = samples.clone();
            let found = self.teach_laws(
                task,
                &mut samples,
                labels.len(),
                seed,
                self.config.law_rounds as u64,
                best,
                &Wishes::NONE,
                |samples| {
                    let updates = self.config.growth.updates(samples.len());
                    self.trainer.practise(&mut session, samples, updates)?;
                    Ok(session.weights.clone())
                },
            )?;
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

    /// Finds out what has to be at stake with each label to reach the goals, and trains with that.
    #[allow(clippy::too_many_arguments)]
    fn pursue(
        &self,
        task: &Task,
        raw: &[RawSample],
        labels: &[EncodedSample],
        say: &[f32],
        seed: u64,
        best: &mut Option<Shortcomings>,
        watch: &mut dyn FnMut(Generation),
    ) -> Result<Option<Built>, BuildError> {
        // Everybody sits an exam. A goal may be about few of the labels, so none can be spared.
        let config = GrowthConfig {
            enough_grades: usize::MAX,
            ..self.config.growth
        };
        let origins = Origins::of(labels);
        let split = Split::new(labels.len(), &origins, &config, &mut Rng::seeded(seed));
        let exams = split.ok_or(TrainError::NoData)?.exams();
        let balancer = Balancer::new(task, raw, labels, say, exams);
        let balanced = balancer.balance(None, &mut |_, lessons, _| {
            self.scout(task, lessons, seed, &config)
        })?;
        if task.spec.hidden == Hidden::Grown {
            return self.evolve_with(
                task, raw, labels, say, &balanced, seed, best, watch, &config,
            );
        }
        let samples = balancer.staked(&balanced.stakes);
        let wishes = Wishes::of(&balancer, &balanced);
        let has_facts = raw.iter().any(|one| one.source.is_fact());
        let habits = has_facts.then(|| Habits::first(&task.spec));
        let habits = habits.map(|habits| (habits, None));
        let weights = self.attempt(task, samples, habits, seed, best, &wishes)?;
        Ok(weights.map(|weights| with_goals(weights, balanced.clone())))
    }

    /// The same for networks that learn from masters. Those of each exam don't know its labels either.
    fn pursue_like_masters(
        &self,
        task: &Task,
        raw: &[RawSample],
        labels: &[EncodedSample],
        say: &[f32],
        seed: u64,
        best: &mut Option<Shortcomings>,
    ) -> Result<Option<Built>, BuildError> {
        let lessons = self.ask_masters(task, labels, FOLDS, seed)?;
        let lessons = lessons.ok_or(TrainError::NoData)?;
        let mut habits = Habits::first(&task.spec);
        if task.spec.hidden == Hidden::Grown {
            habits = self.smallest_that_understands(task, &lessons, habits, seed)?;
        }
        let config = GrowthConfig {
            enough_grades: usize::MAX,
            ..self.config.growth
        };
        let origins = Origins::of(labels);
        let split = Split::new(labels.len(), &origins, &config, &mut Rng::seeded(seed));
        let exams = split.ok_or(TrainError::NoData)?.exams();
        let mut heard: Vec<Option<Lessons>> = exams.iter().map(|_| None).collect();
        let balancer = Balancer::new(task, raw, labels, say, exams);
        let balanced = balancer.balance(None, &mut |exam, facts, _| {
            if heard[exam].is_none() {
                heard[exam] = self.ask_masters(task, facts, EXAM_FOLDS, seed)?;
            }
            let lessons = heard[exam].as_ref().ok_or(TrainError::NoData)?;
            let samples = lessons.with_stakes_of(facts);
            Apprentice::with_cuts(self.trainer, task, &samples, &lessons.cuts, habits, seed)
                .listen(&samples, 2)
        })?;
        let mut samples = lessons.with_stakes_of(&balancer.staked(&balanced.stakes));
        let count = samples.len();
        let wishes = Wishes::of(&balancer, &balanced);
        let mut pupil =
            Apprentice::with_cuts(self.trainer, task, &samples, &lessons.cuts, habits, seed);
        let train = |samples: &[_]| pupil.listen(samples, 1);
        let rounds = self.rounds_for_masters(task);
        let found = self.teach_laws(
            task,
            &mut samples,
            count,
            seed,
            rounds,
            best,
            &wishes,
            train,
        )?;
        Ok(found.map(|weights| Built {
            habits: Some(habits),
            ..with_goals(weights, balanced.clone())
        }))
    }

    /// To build a law into a network takes one neuron, and to teach it by examples takes much longer. But
    /// only a network that may have any form can take one more.
    fn rounds_for_masters(&self, task: &Task) -> u64 {
        match task.spec.hidden {
            Hidden::Grown => 0,
            Hidden::Neurons(_) => self.config.law_rounds as u64,
        }
    }

    /// Like [`evolve`](Self::evolve), but fitness is what matters for the goals, and a network is only
    /// good enough if it reaches them.
    #[allow(clippy::too_many_arguments)]
    fn evolve_with(
        &self,
        task: &Task,
        raw: &[RawSample],
        labels: &[EncodedSample],
        say: &[f32],
        scouted: &Balanced,
        seed: u64,
        best: &mut Option<Shortcomings>,
        watch: &mut dyn FnMut(Generation),
        config: &GrowthConfig,
    ) -> Result<Option<Built>, BuildError> {
        let grower = Grower {
            trainer: self.trainer,
            config: *config,
        };
        let staked = Balancer::new(task, raw, labels, say, Vec::new()).staked(&scouted.stakes);
        let mut found_by_laws = Vec::new();
        let mut hunts = 0;
        let mut hunt = |weights: &WeightArtifact| {
            hunts += 1;
            let found = self.breaks(task, weights, labels.len(), seed ^ hunts);
            // Should there be an error, it comes up again when the network learns the laws for good.
            let (_, examples) = found.unwrap_or_default();
            found_by_laws.extend(examples.iter().cloned());
            examples
        };
        let growth = grower.grow(&task.spec, &staked, seed, &mut hunt, watch)?;

        // From the one that is good enough to bigger ones, and only then to smaller ones. A limit for the
        // size can rule out any of them.
        let fits = |weights: &WeightArtifact| {
            let goals = task.goals().iter();
            goals
                .filter(|goal| goal.is_about_size())
                .all(|goal| Measured::of(goal, &task.spec, size_of(weights), []).is_met())
        };
        let (smaller, bigger) = growth.front.split_at(growth.choice);
        let mut candidates: Vec<_> = (bigger.iter().chain(smaller.iter().rev()))
            .filter(|grown| fits(&grown.weights))
            .collect();
        if candidates.is_empty() {
            candidates.extend(smaller.first().or(bigger.first()));
        }
        for grown in candidates.into_iter().take(CANDIDATES) {
            let balancer = Balancer::new(task, raw, labels, say, growth.exams.clone());
            let start = (grown.networks.clone(), scouted.stakes.clone());
            let mut balanced = balancer.balance(Some(start), &mut |_, lessons, weights| {
                let weights = weights.expect("everybody has learned something already");
                let mut session = TrainingSession::new(weights.clone(), Rng::seeded(seed));
                let updates = config.updates(lessons.len()) / 2;
                self.trainer.practise(&mut session, lessons, updates)?;
                Ok(session.weights)
            })?;
            // Until now it has not seen the labels it was graded on.
            let mut samples = balancer.staked(&balanced.stakes);
            let weights = Some(filled(&grown.weights, &samples, seed)).filter(fits);
            let weights = weights.unwrap_or_else(|| grown.weights.clone());
            let mut session = TrainingSession::new(weights, Rng::seeded(seed));
            samples.extend(found_by_laws.iter().cloned());
            let wishes = Wishes::of(&balancer, &balanced);
            let found = self.teach_laws(
                task,
                &mut samples,
                labels.len(),
                seed,
                self.config.law_rounds as u64,
                best,
                &wishes,
                |samples| {
                    let updates = config.updates(samples.len());
                    self.trainer.practise(&mut session, samples, updates)?;
                    Ok(session.weights.clone())
                },
            )?;
            if let Some(weights) = found {
                // These never were without goals.
                balanced.mistakes.without_goals = scouted.mistakes.without_goals;
                return Ok(Some(with_goals(weights, balanced)));
            }
        }
        Ok(None)
    }

    /// Trains until every law holds. What a law was broken by joins the samples, for this many rounds. If
    /// the network may have any form, laws that it still hasn't learned are built in after the last one.
    ///
    /// Returns weights only if they pass every eval case and meet every goal too. Otherwise `best` keeps
    /// what was missing.
    #[allow(clippy::too_many_arguments)]
    fn teach_laws(
        &self,
        task: &Task,
        samples: &mut Vec<EncodedSample>,
        labels: usize,
        seed: u64,
        rounds: u64,
        best: &mut Option<Shortcomings>,
        wishes: &Wishes<'_>,
        mut train: impl FnMut(&[EncodedSample]) -> Result<WeightArtifact, TrainError>,
    ) -> Result<Option<WeightArtifact>, BuildError> {
        for round in 0.. {
            let mut weights = train(samples)?;
            wishes.settle(&mut weights);
            if round >= rounds
                && task.spec.hidden == Hidden::Grown
                && let Some(guarded) = self.guarded(task, &weights, &samples[..labels])
            {
                weights = guarded;
            }
            let (unproven_laws, examples) = self.breaks(task, &weights, labels, seed ^ round)?;
            if examples.is_empty() || round >= rounds {
                let report = self.evaluator.evaluate(&task.spec, &weights, &task.suite);
                let unmet_goals = wishes.unmet(&weights);
                if unproven_laws.is_empty() && unmet_goals.is_empty() && report.is_perfect() {
                    return Ok(Some(weights));
                }
                let new = Shortcomings {
                    report,
                    unproven_laws,
                    unmet_goals,
                };
                let badness = |s: &Shortcomings| {
                    let failures = s.report.failures.len();
                    (failures, s.unproven_laws.len(), s.unmet_goals.len())
                };
                if (best.as_ref()).is_none_or(|best| badness(&new) < badness(best)) {
                    *best = Some(new);
                }
                return Ok(None);
            }
            samples.extend(examples);
        }
        unreachable!("there is a last round")
    }

    /// The same network with a guard for every law that it doesn't keep by a clear margin.
    ///
    /// A guard is a neuron that is 1 if the law applies and 0 otherwise. It speaks louder than all others
    /// together can, and how loud that is follows from the bounds that are used for a proof. So the proof
    /// is certain to succeed. `None` if there is nothing to do, or if it can't be done.
    fn guarded(
        &self,
        task: &Task,
        weights: &WeightArtifact,
        samples: &[EncodedSample],
    ) -> Option<WeightArtifact> {
        /// How sure a guarded answer is at least, as a logit: about 88%.
        const FIRM: f64 = 2.0;
        /// Guards can get in each other's way where regions touch. Then they have to raise their voices
        /// several times.
        const ROUNDS: usize = 20;

        let outputs = 0..task.spec.outputs.len();
        // How far the logit of this output is on the wrong side at most.
        let excess = |weights: &_, law: &RawLaw, region: &_, output: usize| {
            let sign = if law.expected[output] > 0.5 {
                -1.0
            } else {
                1.0
            };
            let most = self.prover.most(weights, output, sign, region);
            most.map(|most| (sign, most + FIRM))
        };
        let mut layers = Layers::from(weights);
        let mut guards = Vec::new();
        for (law, region) in task.laws() {
            let mut is_kept = true;
            for output in outputs.clone() {
                is_kept &= excess(weights, law, region, output)?.1 <= 0.0;
            }
            if !is_kept {
                guards.push((law, region, layers.add_guard(&task.spec, region, samples)?));
            }
        }
        if guards.is_empty() {
            return None;
        }
        for _ in 0..ROUNDS {
            let mut is_done = true;
            for (law, region, guard) in &guards {
                for output in outputs.clone() {
                    let now = WeightArtifact::from(layers.clone());
                    let (sign, excess) = excess(&now, law, region, output)?;
                    if excess > 0.0 {
                        // A little more, so that rounding doesn't call for another round.
                        layers.listen_more(output, *guard, -sign * (1.01 * excess + 0.01) as f32);
                        is_done = false;
                    }
                }
            }
            if is_done {
                break;
            }
        }
        Some(layers.into())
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

/// What a network has to be good at, apart from laws and eval cases.
#[derive(Clone, Copy)]
struct Wishes<'a>(Option<(&'a Balancer<'a>, &'a Balanced)>);

impl<'a> Wishes<'a> {
    const NONE: Self = Self(None);

    fn of(balancer: &'a Balancer<'a>, balanced: &'a Balanced) -> Self {
        Self(Some((balancer, balanced)))
    }

    /// The last touch, after every training.
    fn settle(&self, weights: &mut WeightArtifact) {
        if let Some((balancer, balanced)) = self.0 {
            balancer.settle(balanced, weights);
        }
    }

    /// Which goals these weights miss, and by how much.
    ///
    /// What counts is what similar networks make of labels that they haven't seen. Still, the one that
    /// ships has to be as good on those that it knows.
    fn unmet(&self, weights: &WeightArtifact) -> Vec<String> {
        let Some((balancer, balanced)) = self.0 else {
            return Vec::new();
        };
        let missed = |measured: &[Measured]| {
            let missed = measured.iter().filter(|measured| !measured.is_met());
            missed.map(Measured::problem).collect::<Vec<_>>()
        };
        let unmet = missed(&balanced.measured);
        if !unmet.is_empty() {
            return unmet;
        }
        (missed(&balancer.measure_seen(weights)).into_iter())
            .map(|goal| format!("{goal}, on labels that it has learned from"))
            .collect()
    }
}

fn without_goals(weights: WeightArtifact) -> Built {
    Built {
        weights,
        goals: Vec::new(),
        mistakes: None,
        attention: None,
        habits: None,
    }
}

fn with_goals(weights: WeightArtifact, balanced: Balanced) -> Built {
    let is_numeric = weights.activation == Activation::Identity;
    Built {
        weights,
        goals: balanced.measured,
        mistakes: (!is_numeric).then_some(balanced.mistakes),
        attention: None,
        habits: None,
    }
}

/// The same network, with a few more neurons if that makes it faster. They say nothing at first, and find
/// something to do in the training that follows.
fn filled(weights: &WeightArtifact, samples: &[EncodedSample], seed: u64) -> WeightArtifact {
    let mut rng = Rng::seeded(seed);
    let apply = |weights: WeightArtifact, one: Mutation| one.apply(&weights, samples, &mut rng);
    Mutation::fill(weights.shape).fold(weights.clone(), apply)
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
        assert_eq!(watched.weights, build(&task, &labels).unwrap());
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
