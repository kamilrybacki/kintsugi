use std::cmp::Ordering;

use nemalite::WeightArtifact;
use nemalite::domain::{FunctionSpec, Hidden, Shape};

use super::building::Builder;
use super::weighing::{Attention, Weigher};
use crate::domain::{Cut, EncodedSample, Pieces, Rng, Scale, Task, TrainingSession};
use crate::ports::{ModelTrainer, Practice, TrainError};

/// How long networks practise that learn from facts: how often they see each label, and how many updates that
/// are at least. First those that are only tried out, then those that are going to ship.
const TRIAL: (usize, usize) = (15, 300);
const DILIGENCE: (usize, usize) = (200, 2_000);
/// After a law was broken, a network only has to learn that. This many times less.
const REPETITION: usize = 3;
/// A network that takes over from another one starts with this share of its weights and with that share of new
/// ones. Without the new ones it would hardly learn anything new, see Ash and Adams, "On Warm-Starting Neural
/// Network Training".
const HERITAGE: (f32, f32) = (0.7, 0.3);
/// It needs this many times fewer updates.
const HEAD_START: usize = 2;
/// Labels per update, see `TrainerConfig`.
pub(super) const BATCH: usize = 32;
/// Inputs are scaled, so steps can be longer than usual.
const LEARNING_RATE: f32 = 0.04;
/// How a network learns from masters: updates, how long the steps are, and how strongly its neurons
/// prefer to look at few inputs. Masters have left out the noise already, so it needs no modesty and can
/// take its time.
const LISTENING: (usize, f32, f32) = (40_000, 0.01, 0.3);
/// From networks that believe every single fact to those that only believe what many have in common. The
/// first is where they start.
const MODESTIES: [f32; 4] = [0.03, 0.09, 0.27, 0.81];
/// From networks that look at all inputs to those that look at the ones that matter most. The second is where
/// they start.
const FOCUSES: [f32; 5] = [0.0, 0.1, 0.3, 1.0, 3.0];
/// To judge habits, networks practise this many times less than the final one. What a size is good for takes
/// longer to show, so with `hidden = auto` it's the second number.
const PROBATION: (usize, usize) = (3, 2);
/// Neurons per layer that a network of `hidden = auto` starts with, and the most it may have.
const NEURONS: (usize, usize) = (16, 32);
/// Most hidden layers that it may have.
const LAYERS: usize = 3;
/// Fewer facts can't tell which habits are better.
const ENOUGH: usize = 40;
/// What a bigger network has to be better by: standard errors, a share of the loss, and a loss that anybody
/// would notice. All three of them.
const WORTH_IT: (f32, f32, f32) = (1.0, 0.05, 0.01);
/// Share of the facts that a bigger network has to get right in addition.
const MORE_RIGHT: f32 = 0.003;
/// Standard errors that a smaller one may be worse by.
const SPARE: f32 = 0.5;

/// How a network learns best from the facts about a function. What suits one with noise doesn't suit another
/// where every answer is certain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Habits {
    /// The layers behind the pieces, if there are any.
    pub shape: Shape,
    /// Most pieces that a number is cut into. Zero if a network sees its inputs as they are.
    pub pieces: usize,
    /// How many pieces come on top of that where trees have cut, see [`Pieces::with_cuts`].
    pub cuts: usize,
    /// How strongly it prefers small weights, see [`Practice`].
    pub modesty: f32,
    /// How strongly its neurons prefer to look at few inputs, see [`Practice`].
    pub focus: f32,
}

impl Habits {
    /// Before anybody knows better.
    pub fn first(spec: &FunctionSpec) -> Self {
        Self {
            shape: match spec.hidden {
                Hidden::Neurons(_) => spec.shape(),
                Hidden::Grown => Shape::new(spec.inputs.len(), NEURONS.0, spec.outputs.len()),
            },
            pieces: 0,
            cuts: 0,
            modesty: MODESTIES[0],
            focus: FOCUSES[1],
        }
    }

    /// With this many times as many neurons in each layer, but not more than it may have.
    pub(super) fn wider(self, factor: usize) -> Self {
        let layers = self.shape.hidden_layers().iter();
        let layers: Vec<_> =
            (layers.map(|&width| (width * factor).min(NEURONS.1.max(width)))).collect();
        self.with(&layers)
    }

    fn with(self, layers: &[usize]) -> Self {
        Self {
            shape: Shape::deep(self.shape.inputs, layers, self.shape.outputs),
            ..self
        }
    }

    /// The same with one mutation: more or less modest or focused and, if it may grow, twice or half as
    /// wide or with a layer more or less.
    fn mutations(self, may_grow: bool) -> Vec<Self> {
        let mut mutations = Vec::new();
        for modesty in neighbours(&MODESTIES, self.modesty) {
            mutations.push(Self { modesty, ..self });
        }
        for focus in neighbours(&FOCUSES, self.focus) {
            mutations.push(Self { focus, ..self });
        }
        if may_grow {
            let layers = self.shape.hidden_layers();
            let widest = layers.iter().copied().max().unwrap_or(1);
            let narrowest = layers.iter().copied().min().unwrap_or(1);
            let all = |change: fn(usize) -> usize| -> Vec<_> {
                layers.iter().map(|&width| change(width)).collect()
            };
            if 2 * widest <= NEURONS.1 {
                mutations.push(self.with(&all(|width| 2 * width)));
            }
            if layers.len() < LAYERS {
                mutations.push(self.with(&[layers, &layers[layers.len() - 1..]].concat()));
            }
            if narrowest > 1 {
                mutations.push(self.with(&all(|width| width / 2)));
            }
            if layers.len() > 1 {
                mutations.push(self.with(&layers[1..]));
            }
        }
        mutations
    }
}

/// The next higher and the next lower one of these values.
fn neighbours(values: &[f32], value: f32) -> impl Iterator<Item = f32> {
    let at = values.iter().position(|one| *one == value).unwrap_or(0);
    let neighbours = [Some(at + 1), at.checked_sub(1)].into_iter().flatten();
    neighbours.filter_map(|at| values.get(at).copied())
}

/// A network that learns from facts.
pub(super) struct Apprentice<'a, M> {
    trainer: &'a M,
    /// Of the network behind the pieces.
    session: TrainingSession,
    pieces: Option<Pieces>,
    /// Of what that network sees.
    scale: Scale,
    habits: Habits,
    /// Whether it has practised before.
    has_practised: bool,
    /// Whether it knows something from the beginning.
    is_heir: bool,
}

impl<'a, M: ModelTrainer> Apprentice<'a, M> {
    pub(super) fn new(
        trainer: &'a M,
        task: &Task,
        lessons: &[EncodedSample],
        habits: Habits,
        seed: u64,
    ) -> Self {
        Self::with_cuts(trainer, task, lessons, &[], habits, seed)
    }

    /// Also knows where trees have cut, with the most important cuts first.
    pub(super) fn with_cuts(
        trainer: &'a M,
        task: &Task,
        lessons: &[EncodedSample],
        cuts: &[Cut],
        habits: Habits,
        seed: u64,
    ) -> Self {
        let cuts = &cuts[..habits.cuts.min(cuts.len())];
        let mut rng = Rng::seeded(seed);
        let pieces = match habits.pieces {
            0 => None,
            most => Pieces::of(&task.spec, lessons, most).map(|pieces| pieces.with_cuts(cuts)),
        };
        let (shape, scale) = match &pieces {
            None => (habits.shape, Scale::of(lessons)),
            Some(pieces) => {
                let scale = Scale::of(&pieces.cut_all(lessons));
                let layers = habits.shape.hidden_layers();
                let shape = Shape::deep(scale.width(), layers, task.spec.outputs.len());
                (shape, scale)
            }
        };
        let weights = trainer.initialize_in(&task.spec, shape, &mut rng);
        Self {
            trainer,
            session: TrainingSession::new(weights, rng),
            pieces,
            scale,
            habits,
            has_practised: false,
            is_heir: false,
        }
    }

    /// Starts from what this network knows, if it has the same shape.
    pub(super) fn taking_over(mut self, from: Option<&WeightArtifact>) -> Self {
        let is_alike = |old: &&WeightArtifact| old.shape == self.habits.shape;
        let Some(old) = from.filter(is_alike).filter(|_| self.pieces.is_none()) else {
            return self;
        };
        let old = self.scale.unfold(old);
        for (weight, old) in self.session.weights.params.iter_mut().zip(old.params) {
            *weight = HERITAGE.0 * old + HERITAGE.1 * *weight;
        }
        self.is_heir = true;
        self
    }

    /// Practises until it's good enough to ship. The next time, there are only a few more lessons.
    pub(super) fn practise(
        &mut self,
        lessons: &[EncodedSample],
    ) -> Result<WeightArtifact, TrainError> {
        let updates = diligence(lessons);
        let updates = match (self.has_practised, self.is_heir) {
            (true, _) => updates / REPETITION,
            (false, true) => updates / HEAD_START,
            (false, false) => updates,
        };
        self.has_practised = true;
        self.spend(lessons, updates)
    }

    /// Learns from what masters have written down, this many times shorter than usual.
    pub(super) fn listen(
        &mut self,
        lessons: &[EncodedSample],
        shorter: usize,
    ) -> Result<WeightArtifact, TrainError> {
        let (updates, learning_rate, focus) = LISTENING;
        let shorter = shorter * if self.has_practised { REPETITION } else { 1 };
        self.has_practised = true;
        let practice = Practice {
            updates: updates / shorter,
            learning_rate,
            modesty: 0.0,
            focus,
        };
        self.practise_like(lessons, practice)
    }

    pub(super) fn spend(
        &mut self,
        lessons: &[EncodedSample],
        updates: usize,
    ) -> Result<WeightArtifact, TrainError> {
        let practice = Practice {
            updates,
            learning_rate: LEARNING_RATE,
            modesty: self.habits.modesty,
            focus: self.habits.focus,
        };
        self.practise_like(lessons, practice)
    }

    fn practise_like(
        &mut self,
        lessons: &[EncodedSample],
        practice: Practice,
    ) -> Result<WeightArtifact, TrainError> {
        let lessons = match &self.pieces {
            None => self.scale.apply(lessons),
            Some(pieces) => self.scale.apply(&pieces.cut_all(lessons)),
        };
        (self.trainer).practise_like(&mut self.session, &lessons, practice)?;
        let network = self.scale.fold(&self.session.weights);
        Ok(match &self.pieces {
            None => network,
            Some(pieces) => pieces.put_before(&network),
        })
    }
}

/// Updates that a network needs to be good enough to ship.
fn diligence(lessons: &[EncodedSample]) -> usize {
    (lessons.len() * DILIGENCE.0 / BATCH).max(DILIGENCE.1)
}

impl<M: ModelTrainer, E, P> Builder<'_, M, E, P> {
    /// Trains a network just long enough to tell whether these lessons or habits are better than others.
    pub(super) fn try_out(
        &self,
        task: &Task,
        lessons: &[EncodedSample],
        habits: Habits,
        seed: u64,
    ) -> Result<WeightArtifact, TrainError> {
        let updates = (lessons.len() * TRIAL.0 / BATCH).max(TRIAL.1);
        Apprentice::new(self.trainer, task, lessons, habits, seed).spend(lessons, updates)
    }

    /// Looks for better habits, one mutation at a time. Each is judged by two networks that learn from one
    /// half of the facts and are asked about the other one. If the size is up to the network, a bigger one
    /// has to be clearly better, and a smaller one may be a little worse. Two common sizes always take part,
    /// so that nobody is stuck with one that was good for few facts.
    pub(super) fn adapt(
        &self,
        task: &Task,
        weigher: &Weigher<'_>,
        attention: Option<&Attention>,
        start: Habits,
        seed: u64,
    ) -> Result<Habits, TrainError> {
        if weigher.facts() < ENOUGH {
            return Ok(start);
        }
        let may_grow = task.spec.hidden == Hidden::Grown;
        let probation = if may_grow { PROBATION.1 } else { PROBATION.0 };
        let grade = |habits, rival: Option<&[_]>| {
            weigher.halves(attention, rival, &mut |lessons| {
                let updates = diligence(lessons) / probation;
                Apprentice::new(self.trainer, task, lessons, habits, seed).spend(lessons, updates)
            })
        };
        let mut here = start;
        let mut best = grade(here, None)?.expect("it has no rival");
        let mut tried = vec![here];
        'search: loop {
            let founders = [&[NEURONS.0][..], &[NEURONS.0; 2]].map(|layers| here.with(layers));
            let founders = founders.into_iter().filter(|_| may_grow);
            for next in here.mutations(may_grow).into_iter().chain(founders) {
                if tried.contains(&next) {
                    continue;
                }
                tried.push(next);
                let Some(grades) = grade(next, Some(&best))? else {
                    continue;
                };
                let (gain, error) = weigher.gap(&best, &grades);
                let is_better = match next.shape.param_count().cmp(&here.shape.param_count()) {
                    Ordering::Greater => {
                        let (errors, share, least) = WORTH_IT;
                        let hurdle = (errors * error).max(share * weigher.loss(&best)).max(least);
                        // It's not enough to be surer of the same answers.
                        let more_right = weigher.wrong(&best) - weigher.wrong(&grades);
                        gain > hurdle && more_right > MORE_RIGHT
                    }
                    Ordering::Equal => gain > 0.0,
                    Ordering::Less => gain > -SPARE * error,
                };
                if is_better {
                    here = next;
                    if gain > 0.0 {
                        best = grades;
                    }
                    continue 'search;
                }
            }
            return Ok(here);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
    use crate::domain::{RawSample, SAMPLE_SPEC as SPEC, Source};
    use crate::services::BuildConfig;
    use nemalite::domain::{Feature, RawCase};

    const PLACE: &[Feature] = &[
        Feature::range("x", -1.0, 1.0),
        Feature::range("y", -1.0, 1.0),
    ];

    /// What habits it finds for facts about places, and how often it's wrong about other places.
    fn learn(
        hidden: Hidden,
        count: usize,
        noise: f32,
        rule: fn(f32, f32) -> bool,
    ) -> (Habits, f32) {
        let spec = FunctionSpec {
            inputs: PLACE,
            hidden,
            ..SPEC
        };
        let case = RawCase {
            input: vec![0.0, 0.0],
            expected: vec![0.0],
        };
        let task = Task::new(spec, [case], []).unwrap();
        let mut rng = Rng::seeded(2);
        let mut facts = |count, noise| -> Vec<_> {
            (0..count)
                .map(|_| {
                    let (x, y) = (rng.between(-1.0, 1.0), rng.between(-1.0, 1.0));
                    let is_wrong = rng.unit() < noise;
                    let target = f32::from(u8::from(rule(x, y) != is_wrong));
                    RawSample::new([x, y], [target]).by(Source::Feedback)
                })
                .collect()
        };
        let (raw, others) = (facts(count, noise), facts(2_000, 0.0));
        let encode = |raw: &[RawSample]| -> Vec<_> {
            raw.iter().map(|one| one.encode(&spec).unwrap()).collect()
        };
        let encoded = encode(&raw);
        let trainer = SimpleMlpTrainer::default();
        let builder = Builder {
            trainer: &trainer,
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        };
        let weigher = Weigher::new(&task, &raw, &encoded);
        let habits = (builder.adapt(&task, &weigher, None, Habits::first(&spec), 1)).unwrap();
        let mut apprentice = Apprentice::new(&trainer, &task, &encoded, habits, 1);
        let weights = apprentice.practise(&encoded).unwrap();
        let wrong = encode(&others).into_iter().filter(|one| {
            let logits = super::super::balancing::logits(&weights, one);
            (logits[0] > 0.0) != (one.target[0] > 0.5)
        });
        (habits, wrong.count() as f32 / others.len() as f32)
    }

    fn diagonal(x: f32, y: f32) -> bool {
        x + y > 0.3
    }

    /// Two arms wound around each other.
    fn spiral(x: f32, y: f32) -> bool {
        let radius = (x * x + y * y).sqrt();
        let turned = 6.0 * radius;
        (x * turned.cos() + y * turned.sin()) > 0.0
    }

    #[test]
    fn noise_does_not_lead_it_astray() {
        let fixed = Hidden::Neurons(16);
        for (noise, limit) in [(0.0, 0.02), (0.1, 0.04), (0.3, 0.09)] {
            let (habits, wrong) = learn(fixed, 600, noise, diagonal);
            assert!(wrong < limit, "{habits:?}: {wrong} with {noise} noise");
            assert_eq!(habits.shape.hidden, 16);
        }
    }

    #[test]
    fn a_network_is_as_big_as_the_task_is_hard() {
        let (easy, wrong) = learn(Hidden::Grown, 600, 0.2, diagonal);
        assert!(wrong < 0.05 && easy.shape.hidden <= 16, "{easy:?}, {wrong}");
        let (hard, wrong) = learn(Hidden::Grown, 1_500, 0.0, spiral);
        assert!(wrong < 0.06, "{hard:?}, {wrong}");
        assert!(hard.shape.param_count() > 4 * easy.shape.param_count());
        let (_, stuck) = learn(Hidden::Neurons(4), 1_500, 0.0, spiral);
        assert!(stuck > 2.0 * wrong, "{stuck} and {wrong}");
    }

    #[test]
    fn mutations_stay_within_the_limits() {
        let mut habits = Habits::first(&FunctionSpec {
            hidden: Hidden::Grown,
            ..SPEC
        });
        let mut rng = Rng::seeded(1);
        for _ in 0..500 {
            let mutations = habits.mutations(true);
            assert!(!mutations.is_empty() && !mutations.contains(&habits));
            habits = mutations[rng.below(mutations.len())];
            let layers = habits.shape.hidden_layers();
            assert!((1..=LAYERS).contains(&layers.len()));
            assert!(layers.iter().all(|width| (1..=NEURONS.1).contains(width)));
        }
        let fixed = habits.mutations(false);
        assert!(fixed.iter().all(|one| one.shape == habits.shape));
    }
}
