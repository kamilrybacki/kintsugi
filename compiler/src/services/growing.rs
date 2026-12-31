use std::ops::Range;

use nemalite::domain::{Activation, Shape};
use nemalite::{FunctionSpec, WeightArtifact};

use crate::domain::{EncodedSample, Layers, Mutation, Origins, Rng, TrainingSession, losses};
use crate::ports::{ModelTrainer, TrainError};

/// How many standard errors a network may be worse than the best without that being held against it.
const MEASURABLE: f64 = 0.5;

/// How long a network of `hidden = auto` may look for its shape.
///
/// More of anything takes longer and gives other weights for the same labels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrowthConfig {
    /// Networks to start with. Each has twice as many neurons as the one before, starting with one.
    pub founders: usize,
    /// New networks per generation.
    pub offspring: usize,
    /// Generations without a better network after which growing ends.
    pub patience: usize,
    /// Generations without a smaller network after which cutting ends.
    pub thrift: usize,
    /// Upper bound for the generations of growing.
    pub max_generations: usize,
    /// Most neurons in one layer.
    pub max_width: usize,
    /// Passes over the labels that a changed network gets before it is graded.
    pub epochs: usize,
    /// Mini-batches that it gets at least, however few labels there are.
    pub min_updates: usize,
    /// Most ways to split the labels into those to learn from and those to be graded on.
    pub folds: usize,
    /// Labels to be graded on that are enough to tell two networks apart.
    pub enough_grades: usize,
}

impl Default for GrowthConfig {
    fn default() -> Self {
        Self {
            founders: 5,
            offspring: 8,
            patience: 5,
            thrift: 2,
            max_generations: 40,
            max_width: 64,
            epochs: 20,
            min_updates: 400,
            folds: 5,
            enough_grades: 1000,
        }
    }
}

impl GrowthConfig {
    /// Mini-batches to practise with this many labels.
    pub fn updates(&self, samples: usize) -> usize {
        // 32 labels each, see `TrainerConfig`.
        (samples * self.epochs / 32).max(self.min_updates)
    }
}

/// Where a search for a shape stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Generation {
    /// Zero for the founders.
    pub number: usize,
    /// Networks tried so far.
    pub networks: usize,
    /// The one with the lowest loss on labels it has not seen.
    pub best: Shape,
    pub loss: f64,
    /// The smallest one that is not measurably worse.
    pub choice: Shape,
}

/// What came out of a search for a shape.
#[derive(Clone, Debug, PartialEq)]
pub struct Growth {
    /// From the smallest to the biggest network. None is both bigger and worse than another.
    pub front: Vec<Grown>,
    /// Position of the smallest one that is not measurably worse than the best.
    pub choice: usize,
    pub generations: usize,
    pub networks: usize,
    /// Positions of the labels that each network of [`Grown::networks`] was graded on and hasn't seen.
    pub exams: Vec<Vec<usize>>,
}

/// A network and its loss on labels it has not seen.
#[derive(Clone, Debug, PartialEq)]
pub struct Grown {
    pub weights: WeightArtifact,
    /// One per exam. The first one is `weights`.
    pub networks: Vec<WeightArtifact>,
    pub loss: f64,
}

/// Looks for the shape of a network the way evolution would.
///
/// A generation of networks descends from the ones that did best so far, each with one change: some
/// more neurons, one more layer, a few neurons less, two parents in one body, or just more practice.
/// They keep what their parents have learned. Then they learn from most of the labels and are graded
/// on the rest. A network survives as long as no other one is both smaller and better.
///
/// A pure function: the same labels, seed and config give the same networks, byte for byte.
#[derive(Clone, Copy, Debug)]
pub struct Grower<'a, M> {
    pub trainer: &'a M,
    pub config: GrowthConfig,
}

/// A shuffled deck of labels, cut into exams. Labels of the same origin are never in two of them, so nobody
/// is graded on an origin that they have learned from.
#[derive(Debug)]
pub(super) struct Split {
    order: Vec<usize>,
    /// Which part of the deck each exam is.
    exams: Vec<Range<usize>>,
}

impl Split {
    /// `None` without labels.
    pub(super) fn new(
        labels: usize,
        origins: &Origins,
        config: &GrowthConfig,
        rng: &mut Rng,
    ) -> Option<Self> {
        let folds = config.folds.max(1);
        let is_everybody = config.enough_grades == usize::MAX;
        let enough = config.enough_grades.max(1);
        let exam = (labels / 5).clamp(1, enough);
        let some = enough.div_ceil(exam).min(folds);
        if origins.is_known() {
            // The hands that aren't in an exam are for everybody to learn from.
            let (hands, exams) = match is_everybody {
                true => (folds.min(origins.count()), folds),
                false => (labels.div_ceil(exam).min(origins.count()), some),
            };
            if let Some(hands) = origins.deal(hands, rng) {
                let mut order = Vec::with_capacity(labels);
                let mut parts = Vec::with_capacity(hands.len());
                for hand in hands {
                    parts.push(order.len()..order.len() + hand.len());
                    order.extend(hand);
                }
                parts.truncate(exams);
                return Some(Self {
                    order,
                    exams: parts,
                });
            }
        }
        let mut order: Vec<usize> = (0..labels).collect();
        if labels > 1 {
            rng.shuffle(&mut order);
        }
        let exams = if is_everybody {
            // Nobody is spared, so some exams have one label more than others.
            let exams = folds.min(labels);
            let part = |i: usize| i * labels / exams..(i + 1) * labels / exams;
            (0..exams).map(part).collect()
        } else {
            let parts = (0..some).map(|i| i * exam..(i + 1) * exam);
            parts.filter(|part| part.end <= labels).collect()
        };
        (labels > 0).then_some(Self { order, exams })
    }

    /// Positions of the labels in each exam.
    pub(super) fn exams(&self) -> Vec<Vec<usize>> {
        let exams = self.exams.iter().cloned();
        exams.map(|part| self.order[part].to_vec()).collect()
    }

    fn folds(&self, samples: &[EncodedSample]) -> Vec<Fold> {
        let pick = |order: &[usize]| order.iter().map(|&i| samples[i].clone()).collect();
        let fold = |part: &Range<usize>| {
            let exam = &self.order[part.clone()];
            let lessons = [&self.order[..part.start], &self.order[part.end..]].concat();
            Fold {
                // Somebody with a single label has to learn from it, too.
                lessons: pick(if lessons.is_empty() { exam } else { &lessons }),
                exam: pick(exam),
            }
        };
        self.exams.iter().map(fold).collect()
    }
}

/// Labels to learn from and labels to be graded on.
struct Fold {
    lessons: Vec<EncodedSample>,
    exam: Vec<EncodedSample>,
}

/// One shape, trained once per fold.
struct Individual {
    networks: Vec<WeightArtifact>,
    /// Loss for every label of every exam.
    grades: Vec<f32>,
    loss: f64,
}

/// A search under way.
struct Run<'a> {
    spec: &'a FunctionSpec,
    folds: Vec<Fold>,
    front: Front,
    generations: usize,
    networks: usize,
    critic: &'a mut Critic<'a>,
    watch: &'a mut dyn FnMut(Generation),
}

impl Individual {
    /// Grades the networks of all folds. Returns whether the result is a number.
    fn sit_exams(&mut self, folds: &[Fold]) -> bool {
        self.grades.clear();
        for (weights, fold) in self.networks.iter().zip(folds) {
            self.grades.extend(losses(weights, &fold.exam));
        }
        self.loss = mean(
            self.grades.iter().copied().map(f64::from),
            self.grades.len(),
        );
        self.loss.is_finite()
    }

    fn shape(&self) -> Shape {
        self.networks[0].shape
    }

    fn size(&self) -> usize {
        self.shape().param_count()
    }

    /// The same change for the networks of all folds.
    fn mutate(&self, mutation: Mutation, folds: &[Fold], rng: &mut Rng) -> Vec<WeightArtifact> {
        let networks = self.networks.iter().zip(folds);
        networks
            .map(|(weights, fold)| mutation.apply(weights, &fold.lessons, rng))
            .collect()
    }
}

/// Finds samples that a network gets wrong although it must not, or none if there are no such samples.
pub type Critic<'a> = dyn FnMut(&WeightArtifact) -> Vec<EncodedSample> + 'a;

impl<M: ModelTrainer> Grower<'_, M> {
    /// In every generation the network chosen so far faces the `critic`. The samples that come of it
    /// join the lessons and the exams of everybody, so that shapes that can't cope with them die out.
    ///
    /// Tells `watch` about every generation.
    pub fn grow(
        &self,
        spec: &FunctionSpec,
        samples: &[EncodedSample],
        seed: u64,
        critic: &mut Critic<'_>,
        watch: &mut dyn FnMut(Generation),
    ) -> Result<Growth, TrainError> {
        let config = &self.config;
        let mut rng = Rng::seeded(seed);
        let split = self.split(samples, &mut rng)?;
        let mut run = Run {
            spec,
            folds: split.folds(samples),
            front: Front::new(negligible(spec.activation, samples)),
            generations: 0,
            networks: 0,
            critic,
            watch,
        };

        let founders = 0..config.founders.max(1);
        let founders = founders.map(|i| self.newcomer(&run, i, &mut rng)).collect();
        self.generation(&mut run, founders, &mut rng)?;

        let mut waited = 0;
        while waited < config.patience && run.generations < config.max_generations {
            let record = run.front.best().loss;
            if record <= run.front.negligible {
                break;
            }
            let children = (0..config.offspring)
                .filter_map(|_| self.child(&run, &mut rng))
                .collect();
            let loss = self.generation(&mut run, children, &mut rng)?;
            // Tiny gains are not worth waiting for.
            let better = loss < 0.98 * record - 1e-5;
            waited = if better { 0 } else { waited + 1 };
        }

        // What grew in a hurry can do without some of its neurons.
        let mut waited = 0;
        while waited < config.thrift {
            let chosen = &run.front.survivors[run.front.choice()];
            let (shape, size) = (chosen.shape(), chosen.size());
            let depth = shape.hidden_layers().len();
            let layers = (0..config.offspring).map(|i| i % depth);
            let children: Vec<_> = (layers.filter(|&layer| shape.hidden_layers()[layer] > 1))
                .map(|layer| {
                    let cut = Mutation::cut(shape, layer, 2, &mut rng);
                    chosen.mutate(cut, &run.folds, &mut rng)
                })
                .collect();
            if children.is_empty() {
                break;
            }
            self.generation(&mut run, children, &mut rng)?;
            let smaller = run.front.survivors[run.front.choice()].size() < size;
            waited = if smaller { 0 } else { waited + 1 };
        }

        Ok(Growth {
            choice: run.front.choice(),
            front: (run.front.survivors.into_iter())
                .map(|individual| Grown {
                    weights: individual.networks[0].clone(),
                    networks: individual.networks,
                    loss: individual.loss,
                })
                .collect(),
            generations: run.generations,
            networks: run.networks,
            exams: split.exams(),
        })
    }

    /// Raises the children, lets the fittest survive and confronts the chosen one with the critic.
    ///
    /// Returns the lowest loss, before the critic made the exams harder.
    fn generation(
        &self,
        run: &mut Run<'_>,
        children: Vec<Vec<WeightArtifact>>,
        rng: &mut Rng,
    ) -> Result<f64, TrainError> {
        for child in children {
            run.networks += 1;
            if let Some(child) = self.raise(child, &run.folds, 1, rng) {
                run.front.admit(child);
            }
        }
        if run.front.survivors.is_empty() {
            return Err(TrainError::Diverged);
        }
        let best = run.front.best();
        let (loss, shape) = (best.loss, best.shape());
        let chosen = &run.front.survivors[run.front.choice()];
        (run.watch)(Generation {
            number: run.generations,
            networks: run.networks,
            best: shape,
            loss,
            choice: chosen.shape(),
        });
        run.generations += 1;

        // Over and over, even if it is the same network as before. Otherwise one that keeps breaking a
        // law could stay ahead of those that have learned to keep it.
        let hard = (run.critic)(&chosen.networks[0]);
        if !hard.is_empty() {
            for fold in &mut run.folds {
                fold.lessons.extend(hard.iter().cloned());
            }
            // Everybody learns from it, so nobody gets ahead by ignoring the laws.
            for individual in std::mem::take(&mut run.front.survivors) {
                if let Some(individual) = self.raise(individual.networks, &run.folds, 2, rng) {
                    run.front.admit(individual);
                }
            }
            if run.front.survivors.is_empty() {
                return Err(TrainError::Diverged);
            }
        }
        Ok(loss)
    }

    /// Every label is in one exam at most. With few labels all of them are, or luck would decide
    /// which network looks best.
    fn split(&self, samples: &[EncodedSample], rng: &mut Rng) -> Result<Split, TrainError> {
        let origins = Origins::of(samples);
        Split::new(samples.len(), &origins, &self.config, rng).ok_or(TrainError::NoData)
    }

    /// Trains and grades one network per fold, for one `part`th of the usual time. `None` if any of
    /// them diverges.
    fn raise(
        &self,
        mut networks: Vec<WeightArtifact>,
        folds: &[Fold],
        part: usize,
        rng: &mut Rng,
    ) -> Option<Individual> {
        for (weights, fold) in networks.iter_mut().zip(folds) {
            let seed = rng.next_u64();
            let mut session = TrainingSession::new(weights.clone(), Rng::seeded(seed));
            let updates = self.config.updates(fold.lessons.len()) / part;
            (self.trainer)
                .practise(&mut session, &fold.lessons, updates)
                .ok()?;
            *weights = session.weights;
        }
        let mut individual = Individual {
            networks,
            grades: Vec::new(),
            loss: 0.0,
        };
        individual.sit_exams(folds).then_some(individual)
    }

    /// The next network to try, usually a survivor with one change. `None` if it would get too big.
    fn child(&self, run: &Run<'_>, rng: &mut Rng) -> Option<Vec<WeightArtifact>> {
        // Two draws, because more comes from the bigger and better ones.
        let survivors = &run.front.survivors;
        let count = survivors.len();
        let parent = rng.below(count).max(rng.below(count));
        match rng.below(100) {
            // Without fresh blood everybody ends up related, and stuck in the same place.
            0..10 => {
                let founder = rng.below(self.config.founders.max(1));
                Some(self.newcomer(run, founder, rng))
            }
            10..20 if count > 1 => {
                let other = (parent + 1 + rng.below(count - 1)) % count;
                self.join(&survivors[parent], &survivors[other])
            }
            _ => {
                let parent = &survivors[parent];
                let mutation = Mutation::draw(parent.shape(), self.config.max_width, rng);
                Some(parent.mutate(mutation, &run.folds, rng))
            }
        }
    }

    /// Networks that know nothing yet, in the shape of one of the founders.
    fn newcomer(&self, run: &Run<'_>, founder: usize, rng: &mut Rng) -> Vec<WeightArtifact> {
        let neurons = (1 << founder.min(16)).min(self.config.max_width);
        let (inputs, outputs) = (run.spec.inputs.len(), run.spec.outputs.len());
        let shape = Shape::new(inputs, neurons, outputs);
        let fresh = |_: &Fold| self.trainer.initialize_in(run.spec, shape, rng);
        run.folds.iter().map(fresh).collect()
    }

    /// Two parents in one body.
    fn join(&self, one: &Individual, other: &Individual) -> Option<Vec<WeightArtifact>> {
        let networks = (one.networks.iter().zip(&other.networks)).map(|(one, other)| {
            let mut both = Layers::from(one);
            both.join(Layers::from(other));
            WeightArtifact::from(both)
        });
        let networks: Vec<_> = networks.collect();
        let widths = networks[0].shape;
        let fits = widths.hidden_layers().iter().max() <= Some(&self.config.max_width);
        fits.then_some(networks)
    }
}

struct Front {
    /// From the smallest to the biggest. None is both bigger and worse than another.
    survivors: Vec<Individual>,
    /// A loss so small that less makes no difference.
    negligible: f64,
}

impl Front {
    fn new(negligible: f64) -> Self {
        Self {
            survivors: Vec::new(),
            negligible,
        }
    }

    /// Lets a network in unless a smaller one is as good. It drives out those it beats.
    fn admit(&mut self, new: Individual) {
        let beats = |a: &Individual, b: &Individual| a.size() <= b.size() && a.loss <= b.loss;
        if self.survivors.iter().any(|old| beats(old, &new)) {
            return;
        }
        self.survivors.retain(|old| !beats(&new, old));
        let at = self
            .survivors
            .partition_point(|old| old.size() < new.size());
        self.survivors.insert(at, new);
    }

    /// The best one is also the biggest.
    fn best(&self) -> &Individual {
        self.survivors.last().expect("the founders are in")
    }

    /// The smallest network that is not measurably worse than the best, going by how much more it
    /// loses on each label and how much that varies.
    fn choice(&self) -> usize {
        let best = &self.best().grades;
        let good_enough = |individual: &Individual| {
            let count = best.len();
            let losses =
                || (individual.grades.iter().zip(best)).map(|(own, best)| f64::from(own - best));
            let loss = mean(losses(), count);
            let spread = losses().map(|one| (one - loss) * (one - loss));
            let error = mean(spread, count - 1) / count as f64;
            loss <= self.negligible.max(MEASURABLE * error.sqrt())
        };
        // At least the best one is as good as itself.
        (self.survivors.iter().position(good_enough)).unwrap_or(self.survivors.len() - 1)
    }
}

/// A loss that isn't worth another neuron, compared with that of somebody who only knows how common
/// each answer is.
fn negligible(activation: Activation, samples: &[EncodedSample]) -> f64 {
    let outputs = samples[0].target.len();
    let spread = (0..outputs).map(|output| {
        let targets = || samples.iter().map(|s| f64::from(s.target[output]));
        let usual = mean(targets(), samples.len());
        mean(targets().map(|t| (t - usual) * (t - usual)), samples.len())
    });
    let spread = mean(spread, outputs);
    match activation {
        Activation::Identity => 0.001 * spread,
        // Right for a coin toss, and close enough for anything rarer.
        Activation::Sigmoid => 0.005 * 4.0 * std::f64::consts::LN_2 * spread,
    }
}

fn mean(values: impl Iterator<Item = f64>, count: usize) -> f64 {
    values.sum::<f64>() / count.max(1) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::SimpleMlpTrainer;
    use crate::domain::SAMPLE_SPEC as SPEC;

    fn samples(count: usize, seed: u64, rule: fn(f32, f32) -> bool) -> Vec<EncodedSample> {
        let mut rng = Rng::seeded(seed);
        let mut sample = || {
            let (x, y) = (rng.between(-1.0, 1.0), rng.between(-1.0, 1.0));
            EncodedSample {
                input: vec![x, y],
                target: vec![f32::from(u8::from(rule(x, y)))],
                stakes: vec![],
                origin: 0,
            }
        };
        (0..count).map(|_| sample()).collect()
    }

    fn grow(samples: &[EncodedSample], seed: u64) -> Growth {
        let trainer = SimpleMlpTrainer::default();
        let grower = Grower {
            trainer: &trainer,
            config: GrowthConfig::default(),
        };
        (grower.grow(&SPEC, samples, seed, &mut |_| Vec::new(), &mut |_| {})).unwrap()
    }

    fn mistakes(growth: &Growth, samples: &[EncodedSample]) -> usize {
        let losses = losses(&growth.front[growth.choice].weights, samples);
        // More than a coin toss would lose.
        losses.iter().filter(|&&loss| loss > 0.7).count()
    }

    fn line(x: f32, y: f32) -> bool {
        x + y > 0.2
    }

    fn rings(x: f32, y: f32) -> bool {
        let distance = (x * x + y * y).sqrt();
        !(0.35..0.7).contains(&distance)
    }

    #[test]
    fn nobody_is_spared_if_everybody_has_to_sit_an_exam() {
        let config = GrowthConfig {
            enough_grades: usize::MAX,
            ..GrowthConfig::default()
        };
        for count in [1, 2, 4, 5, 9, 23, 100] {
            let samples = samples(count, 1, line);
            let origins = Origins::of(&samples);
            let split = Split::new(count, &origins, &config, &mut Rng::seeded(1)).unwrap();
            let exams = split.exams();
            assert_eq!(exams.len(), count.min(5));
            let sizes = exams.iter().map(Vec::len);
            assert!(sizes.clone().max().unwrap() - sizes.min().unwrap() <= 1);
            let mut graded = exams.concat();
            graded.sort_unstable();
            assert_eq!(graded, (0..count).collect::<Vec<_>>());
            for fold in split.folds(&samples).iter().filter(|_| count > 1) {
                assert_eq!(fold.lessons.len() + fold.exam.len(), count);
                assert!(fold.exam.iter().all(|one| !fold.lessons.contains(one)));
            }
        }
    }

    #[test]
    fn nobody_is_graded_on_an_origin_that_they_know() {
        let mut samples = samples(3000, 1, line);
        for (i, sample) in samples.iter_mut().enumerate() {
            // 60 origins of very different sizes, and 200 labels without one.
            sample.origin = if i < 2800 { 1 + (i * i % 60) as u64 } else { 0 };
        }
        let origins = Origins::of(&samples);
        let everybody = GrowthConfig {
            enough_grades: usize::MAX,
            ..GrowthConfig::default()
        };
        for (config, exams, graded) in [(everybody, 5, 3000), (GrowthConfig::default(), 2, 1200)] {
            let split = Split::new(3000, &origins, &config, &mut Rng::seeded(1)).unwrap();
            let folds = split.folds(&samples);
            assert_eq!(folds.len(), exams);
            let sizes = split.exams().iter().map(Vec::len).sum::<usize>();
            assert!(sizes.abs_diff(graded) < 100, "{sizes}");
            for fold in &folds {
                assert_eq!(fold.lessons.len() + fold.exam.len(), 3000);
                let known: Vec<_> = fold.lessons.iter().map(|one| one.origin).collect();
                let is_known = |one: &EncodedSample| one.origin > 0 && known.contains(&one.origin);
                assert!(!fold.exam.iter().any(is_known));
            }
        }
        // A single origin can't be kept apart from itself.
        samples.iter_mut().for_each(|one| one.origin = 7);
        let origins = Origins::of(&samples);
        let split = Split::new(3000, &origins, &everybody, &mut Rng::seeded(1)).unwrap();
        assert_eq!(split.exams().len(), 5);
    }

    #[test]
    fn a_harder_task_gets_a_bigger_network() {
        let sizes = [line, rings].map(|rule| {
            let growth = grow(&samples(1000, 1, rule), 1);
            let wrong = mistakes(&growth, &samples(1000, 2, rule));
            assert!(wrong < 50, "{wrong} of 1000 wrong");
            growth.front[growth.choice].weights.params.len()
        });
        assert!(sizes[0] < 60 && sizes[1] > 3 * sizes[0], "{sizes:?}");
    }

    #[test]
    fn nothing_to_learn_needs_no_neurons() {
        let mut rng = Rng::seeded(3);
        let mut samples = samples(600, 1, line);
        for sample in &mut samples {
            sample.target[0] = f32::from(u8::from(rng.unit() < 0.3));
        }
        let growth = grow(&samples, 1);
        let shape = growth.front[growth.choice].weights.shape;
        assert!(shape.hidden <= 3, "{shape}");
    }

    #[test]
    fn survivors_are_ordered_and_none_is_beaten() {
        let growth = grow(&samples(300, 1, rings), 2);
        assert!(growth.front.len() > 1);
        for pair in growth.front.windows(2) {
            assert!(pair[0].weights.params.len() < pair[1].weights.params.len());
            assert!(pair[0].loss > pair[1].loss);
        }
    }

    #[test]
    fn growing_is_deterministic() {
        let samples = samples(200, 1, rings);
        assert_eq!(grow(&samples, 5), grow(&samples, 5));
    }

    #[test]
    fn a_critic_makes_networks_change_their_ways() {
        // Nobody ever saw what happens up there.
        let samples: Vec<_> = (samples(600, 1, line).into_iter())
            .filter(|sample| sample.input[1] < 0.6)
            .collect();
        let trap = |x: f32| EncodedSample {
            input: vec![x, 0.9],
            target: vec![0.0],
            stakes: vec![],
            origin: 0,
        };
        let mut hunts = 0;
        let mut critic = |weights: &WeightArtifact| {
            let traps: Vec<_> = (0..40).map(|i| trap(i as f32 / 20.0 - 1.0)).collect();
            let fell_for_it = losses(weights, &traps).iter().any(|&loss| loss > 0.7);
            hunts += usize::from(fell_for_it);
            if fell_for_it { traps } else { Vec::new() }
        };
        let trainer = SimpleMlpTrainer::default();
        let grower = Grower {
            trainer: &trainer,
            config: GrowthConfig::default(),
        };
        let growth = (grower.grow(&SPEC, &samples, 1, &mut critic, &mut |_| {})).unwrap();
        assert!(hunts > 0);
        let traps: Vec<_> = (0..20).map(|i| trap(i as f32 / 10.0 - 1.0)).collect();
        assert_eq!(mistakes(&growth, &traps), 0);
    }

    #[test]
    fn a_handful_of_labels_is_enough_to_start() {
        for count in [1, 2, 3, 7, 12] {
            let growth = grow(&samples(count, 1, line), 1);
            assert!(growth.front.iter().all(|grown| grown.loss.is_finite()));
        }
        let trainer = SimpleMlpTrainer::default();
        let grower = Grower {
            trainer: &trainer,
            config: GrowthConfig::default(),
        };
        let none = grower.grow(&SPEC, &[], 1, &mut |_| Vec::new(), &mut |_| {});
        assert_eq!(none, Err(TrainError::NoData));
    }
}
