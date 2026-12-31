use nemalite::domain::{Activation, FeatureKind, Shape};
use nemalite::inference::{ln, sigmoid};
use nemalite::{FunctionSpec, WeightArtifact};

use super::building::Builder;
use super::learning::{Apprentice, Habits};
use crate::domain::{
    Cut, EncodedSample, Gains, HOLDS, Lines, Manner, Orchard, Origins, Rng, Straightened, Task,
};
use crate::ports::{ModelTrainer, TrainError};

/// Masters of each kind. Each of them has learned from all facts but one part, and is asked about that part.
pub(super) const FOLDS: usize = 8;
/// Fewer of them teach a network that only sits an exam, because every exam needs its own. It gets a
/// little worse by that, so what the exams say is on the safe side.
pub(super) const EXAM_FOLDS: usize = 4;
/// Fewer facts can't be shared out.
pub(super) const ENOUGH: usize = 40;
/// How long a network practises that becomes a master: how often it sees each fact, and how many updates
/// that are at least and at most. With thousands of facts it has seen enough before it has seen each of
/// them that often.
const PRACTICE: (usize, usize, usize) = (120, 2_000, 12_000);
/// Pieces, neurons, modesty and focus of the networks among the masters. The first one believes every
/// single fact, the second one only what many have in common, and the third one sees steps and what takes
/// two of them to see.
const NETWORKS: [(usize, &[usize], f32, f32); 3] = [
    (0, &[16], 0.03, 0.1),
    (0, &[16], 0.81, 0.3),
    (4, &[16, 16], 0.27, 0.1),
];
/// Rounds of picking the next voice for the council.
const VOICES: usize = 25;
/// Invented inputs per fact, and about how many there are at least and at most.
const INVENTED: usize = 16;
const FEW: usize = 10_000;
const MANY: usize = 60_000;
/// Facts to look for similar ones among, and how many of the most similar ones take part.
const CROWD: usize = 400;
const SIMILAR: usize = 8;
/// Chance that an invented input has a value from the similar one.
const SWAPPED: f32 = 0.5;
/// How much a fact counts next to what the masters say who haven't seen it.
const TRUTH: f32 = 0.5;
/// How surely a master may be wrong. One that is certain of everything would otherwise never get a voice.
const LEAST_CHANCE: f32 = 1e-5;

/// What learners make of the facts that are too big to ship, written down so that a small network can
/// learn it.
///
/// Facts are few and noisy. A small network that learns from them alone picks up some of the noise, and a
/// different part of it with every start. Many learners of different kinds make different mistakes, so
/// their average is better than any of them, but thousands of times too big. It has an opinion on every
/// input though, not only on those with a label. With as many examples as it wants, a small network can
/// learn most of what they know together: Bucilă, Caruana and Niculescu-Mizil, "Model Compression"
/// (2006); for tables, Fakoor et al., "Fast, Accurate, and Simple Models for Tabular Data via Augmented
/// Distillation" (2020).
///
/// What is a fact stays one: masters are only asked about facts that they haven't seen, and laws overrule
/// them.
#[derive(Debug)]
pub(super) struct Lessons {
    /// First the facts, and then those that were made from them.
    pub(super) samples: Vec<EncodedSample>,
    /// The fact that each of them was made from.
    parents: Vec<usize>,
    /// Where the trees among the masters have cut, with the most important cuts first.
    pub(super) cuts: Vec<Cut>,
    /// Some more invented ones, to see how much of it a network has understood.
    exam: Vec<EncodedSample>,
}

impl Lessons {
    /// The same lessons, if this is at stake with the facts. What was made from a fact matters as much.
    pub(super) fn with_stakes_of(&self, facts: &[EncodedSample]) -> Vec<EncodedSample> {
        let lessons = self.samples.iter().zip(&self.parents);
        lessons
            .map(|(lesson, &parent)| EncodedSample {
                stakes: facts[parent].stakes.clone(),
                ..lesson.clone()
            })
            .collect()
    }
}

/// What all masters of one kind say.
struct Voice {
    /// About the facts that they haven't seen.
    facts: Vec<Vec<f32>>,
    /// About the invented inputs, on average.
    invented: Vec<Vec<f32>>,
}

/// An input that nobody has seen, and the fact that it was made from.
struct Invented {
    input: Vec<f32>,
    parent: usize,
}

impl<M: ModelTrainer, E, P> Builder<'_, M, E, P> {
    /// Asks the masters. `None` if there are too few facts.
    pub(super) fn ask_masters(
        &self,
        task: &Task,
        facts: &[EncodedSample],
        folds: usize,
        seed: u64,
    ) -> Result<Option<Lessons>, TrainError> {
        if facts.len() < ENOUGH {
            return Ok(None);
        }
        let spec = &task.spec;
        let mut rng = Rng::seeded(seed);
        let Some((folds, dealt)) = share_out(facts, folds, &mut rng) else {
            return Ok(None);
        };
        let part = |fold: usize, is_exam: bool| -> Vec<usize> {
            let part = (dealt.iter()).filter(|(_, own)| (*own == fold) == is_exam);
            part.map(|(fact, _)| *fact).collect()
        };
        let invented = invent(spec, facts, &mut rng);
        let ask = |answers: &mut dyn FnMut(usize) -> Result<Answer, TrainError>| {
            let mut voice = Voice {
                facts: vec![Vec::new(); facts.len()],
                invented: vec![vec![0.0; spec.outputs.len()]; invented.len()],
            };
            for fold in 0..folds {
                let answer = answers(fold)?;
                for fact in part(fold, true) {
                    voice.facts[fact] = answer(&facts[fact].input);
                }
                for (sum, one) in voice.invented.iter_mut().zip(&invented) {
                    add(sum, &answer(&one.input), 1.0 / folds as f32);
                }
            }
            Ok::<_, TrainError>(voice)
        };

        let orchard = Orchard::new(spec.activation, facts);
        let (mut voices, mut gains) = (Vec::new(), Gains::default());
        for manner in Manner::ALL {
            voices.push(ask(&mut |fold| {
                let trees = orchard.grow(manner, &part(fold, false), &part(fold, true), &mut rng);
                orchard.weigh(&trees, &mut gains);
                let activation = spec.activation;
                Ok(Box::new(move |input: &[f32]| {
                    activated(activation, trees.logits(input))
                }))
            })?);
        }
        for (pieces, layers, modesty, focus) in NETWORKS {
            let habits = Habits {
                shape: Shape::deep(spec.inputs.len(), layers, spec.outputs.len()),
                pieces,
                cuts: 0,
                modesty,
                focus,
            };
            voices.push(ask(&mut |fold| {
                let lessons: Vec<_> = (part(fold, false).into_iter())
                    .map(|fact| facts[fact].clone())
                    .collect();
                let (often, least, most) = PRACTICE;
                let updates = (lessons.len() * often / super::learning::BATCH).clamp(least, most);
                let seed = seed ^ (1 + fold as u64);
                let mut master = Apprentice::new(self.trainer, task, &lessons, habits, seed);
                let weights = master.spend(&lessons, updates)?;
                Ok(Box::new(move |input: &[f32]| answer(&weights, input)))
            })?);
        }
        let parts: Vec<_> = (0..folds)
            .map(|fold| (part(fold, false), part(fold, true)))
            .collect();
        let (straightened, lines) = draw_lines(spec.activation, facts, &parts);
        voices.push(ask(&mut |fold| {
            let (activation, straightened) = (spec.activation, straightened.clone());
            let lines = lines[fold].clone();
            Ok(Box::new(move |input: &[f32]| {
                activated(activation, lines.logits(&straightened.apply(input)))
            }))
        })?);
        let council = council(spec.activation, &voices, facts);
        let cuts = orchard.cuts(&gains);
        let lessons = write_down(task, facts, &invented, &voices, &council);
        Ok(Some(Lessons { cuts, ..lessons }))
    }

    /// The smallest of these networks that has understood about as much as any of them.
    pub(super) fn smallest_that_understands(
        &self,
        task: &Task,
        lessons: &Lessons,
        habits: Habits,
        seed: u64,
    ) -> Result<Habits, TrainError> {
        /// Pieces, cuts of trees and neurons, from small to large.
        const SIZES: [(usize, usize, &[usize]); 6] = [
            (0, 0, &[16]),
            (4, 0, &[16]),
            (4, 0, &[16, 16]),
            (6, 0, &[32, 32]),
            (6, 64, &[32, 32]),
            (6, 256, &[64, 32]),
        ];
        /// So many are always tried. A larger one takes longer, so its turn only comes if none but the last
        /// one before it was good enough, or if all of them have missed this much.
        const USUAL: usize = 4;
        const MISSED: f64 = 0.01;
        /// Share of what a network could still learn that isn't worth a bigger one, and what nobody would
        /// notice.
        const SPARE: (f64, f64) = (0.1, 0.0002);

        let mean = |losses: &mut dyn Iterator<Item = f32>| {
            losses.map(f64::from).sum::<f64>() / lessons.exam.len().max(1) as f64
        };
        let least = mean(
            &mut (lessons.exam.iter()).map(|one| least_loss(task.spec.activation, &one.target)),
        );
        let mut tried: Vec<(Habits, f64)> = Vec::new();
        let best =
            |tried: &[(Habits, f64)]| tried.iter().map(|one| one.1).fold(f64::INFINITY, f64::min);
        // The first one that is good enough, next to the best of all.
        let found = |tried: &[(Habits, f64)]| {
            let best = best(tried);
            let enough = best + (SPARE.0 * (best - least)).max(SPARE.1);
            tried.iter().position(|one| one.1 <= enough)
        };
        for (pieces, cuts, layers) in SIZES {
            let is_understood = best(&tried) - least <= MISSED;
            if tried.len() >= USUAL && found(&tried) < Some(tried.len() - 1) && is_understood {
                break;
            }
            let shape = Shape::deep(task.spec.inputs.len(), layers, task.spec.outputs.len());
            let habits = Habits {
                shape,
                pieces,
                cuts,
                ..habits
            };
            let samples = &lessons.samples;
            let mut pupil =
                Apprentice::with_cuts(self.trainer, task, samples, &lessons.cuts, habits, seed);
            let weights = pupil.listen(samples, 2)?;
            let losses = crate::domain::losses(&weights, &lessons.exam);
            tried.push((habits, mean(&mut losses.into_iter())));
        }
        Ok(tried[found(&tried).expect("the best one is good enough")].0)
    }
}

type Answer = Box<dyn Fn(&[f32]) -> Vec<f32>>;

/// How many parts there are, and which one each fact belongs to. `None` if so few are left without one of them that
/// nobody becomes a master by those.
///
/// Whoever knows some facts of an origin would seem to know too much about the others. So an origin is never split,
/// and there are fewer parts if there aren't enough of them.
fn share_out(
    facts: &[EncodedSample],
    folds: usize,
    rng: &mut Rng,
) -> Option<(usize, Vec<(usize, usize)>)> {
    let origins = Origins::of(facts);
    let mut dealt: Vec<(usize, usize)> = Vec::with_capacity(facts.len());
    let hands = origins.deal(folds.min(origins.count()), rng);
    let folds = hands.as_ref().map_or(folds, Vec::len);
    if let Some(hands) = hands {
        let largest = hands.iter().map(Vec::len).max().unwrap_or_default();
        if facts.len() - largest < ENOUGH / 2 {
            return None;
        }
        for (fold, hand) in hands.into_iter().enumerate() {
            dealt.extend(hand.into_iter().map(|fact| (fact, fold)));
        }
        rng.shuffle(&mut dealt);
    } else {
        let mut order: Vec<_> = (0..facts.len()).collect();
        rng.shuffle(&mut order);
        let order = order.into_iter().enumerate();
        dealt.extend(order.map(|(at, fact)| (fact, at % folds)));
    }
    Some((folds, dealt))
}

fn answer(weights: &WeightArtifact, input: &[f32]) -> Vec<f32> {
    let mut hidden = vec![0.0; weights.shape.hidden];
    let mut logits = vec![0.0; weights.shape.outputs];
    (weights.network()).logits(input, &mut hidden, &mut logits);
    activated(weights.activation, logits)
}

/// Chances instead of logits. Those can be averaged without the one who shouts loudest winning.
fn activated(activation: Activation, mut logits: Vec<f32>) -> Vec<f32> {
    if activation == Activation::Sigmoid {
        logits.iter_mut().for_each(|one| *one = sigmoid(*one));
    }
    logits
}

fn add(sum: &mut [f32], values: &[f32], factor: f32) {
    for (sum, value) in sum.iter_mut().zip(values) {
        *sum += factor * value;
    }
}

/// The loss of an answer that is already activated.
fn loss_of(activation: Activation, answer: &[f32], fact: &EncodedSample) -> f32 {
    let parts = answer.iter().zip(&fact.target).enumerate();
    parts
        .map(|(output, (&said, &target))| {
            let weight = fact.stakes.get(output).map_or(1.0, |stake| stake.weight);
            weight
                * match activation {
                    Activation::Identity => (said - target) * (said - target),
                    Activation::Sigmoid => {
                        let yes = ln(said.max(LEAST_CHANCE));
                        let no = ln((1.0 - said).max(LEAST_CHANCE));
                        -target * yes - (1.0 - target) * no
                    }
                }
        })
        .sum()
}

/// What nobody can get below, because the masters aren't sure themselves. A mean, as in
/// [`crate::domain::loss`].
fn least_loss(activation: Activation, target: &[f32]) -> f32 {
    let fact = EncodedSample {
        input: Vec::new(),
        target: target.to_vec(),
        stakes: Vec::new(),
        origin: 0,
    };
    loss_of(activation, target, &fact) / target.len() as f32
}

/// The simplest of the masters. `parts` are the facts that each of them learns from and those that it's asked
/// about. How strongly their weights are held back is the same for all of them, so all facts can say what
/// is best.
fn draw_lines(
    activation: Activation,
    facts: &[EncodedSample],
    parts: &[(Vec<usize>, Vec<usize>)],
) -> (Straightened, Vec<Lines>) {
    let straightened = Straightened::new(facts);
    let inputs: Vec<_> = (facts.iter())
        .map(|fact| straightened.apply(&fact.input))
        .collect();
    let mut losses = [0.0; HOLDS.len()];
    let mut masters = Vec::with_capacity(parts.len());
    for (lessons, exam) in parts {
        let samples: Vec<_> = lessons.iter().map(|&fact| &facts[fact]).collect();
        let seen: Vec<_> = lessons.iter().map(|&fact| inputs[fact].clone()).collect();
        let lines = Lines::draw(activation, &seen, &samples);
        for (loss, lines) in losses.iter_mut().zip(&lines) {
            for &fact in exam {
                let said = activated(activation, lines.logits(&inputs[fact]));
                *loss += f64::from(loss_of(activation, &said, &facts[fact]));
            }
        }
        masters.push(lines);
    }
    let best = (0..HOLDS.len()).min_by(|&a, &b| losses[a].total_cmp(&losses[b]));
    let best = best.expect("there are several");
    let chosen = masters.into_iter().map(|mut lines| lines.swap_remove(best));
    (straightened, chosen.collect())
}

/// How much each kind of master has to say.
///
/// One voice after the other goes to whoever makes the average better, as in Caruana et al., "Ensemble
/// Selection from Libraries of Models" (2004). Everybody is only judged by facts they haven't seen.
fn council(activation: Activation, voices: &[Voice], facts: &[EncodedSample]) -> Vec<f32> {
    let mut counts = vec![0_usize; voices.len()];
    let mut sum = vec![vec![0.0; facts[0].target.len()]; facts.len()];
    let mut best = (f64::INFINITY, counts.clone());
    let mut mean = Vec::new();
    for round in 1..=VOICES {
        let mut choice = (f64::INFINITY, 0);
        for (which, voice) in voices.iter().enumerate() {
            let mut loss = 0.0;
            for ((sum, said), fact) in sum.iter().zip(&voice.facts).zip(facts) {
                mean.clear();
                mean.extend(sum.iter().zip(said).map(|(a, b)| (a + b) / round as f32));
                loss += f64::from(loss_of(activation, &mean, fact));
            }
            if loss < choice.0 {
                choice = (loss, which);
            }
        }
        let (loss, which) = choice;
        counts[which] += 1;
        for (sum, said) in sum.iter_mut().zip(&voices[which].facts) {
            add(sum, said, 1.0);
        }
        if loss < best.0 {
            best = (loss, counts.clone());
        }
    }
    let all = best.1.iter().sum::<usize>().max(1) as f32;
    best.1.iter().map(|&count| count as f32 / all).collect()
}

/// Inputs that could be real: each is a fact with some values from a similar one.
fn invent(spec: &FunctionSpec, facts: &[EncodedSample], rng: &mut Rng) -> Vec<Invented> {
    let count = facts.len();
    let times = INVENTED
        .max(FEW.div_ceil(count))
        .min(MANY.div_ceil(count))
        .max(1);
    let spreads: Vec<_> = (0..spec.inputs.len())
        .map(|slot| {
            let values = || facts.iter().map(|one| one.input[slot]);
            let mean = values().sum::<f32>() / count as f32;
            let squares = values().map(|value| (value - mean) * (value - mean));
            // What never changes doesn't make a difference either.
            (squares.sum::<f32>() / count as f32).max(1e-6)
        })
        .collect();
    let mut invented = Vec::with_capacity(times * count);
    for (parent, fact) in facts.iter().enumerate() {
        let mut similar: Vec<_> = (0..CROWD.min(count))
            .map(|_| {
                let other = rng.below(count);
                let pairs = facts[other].input.iter().zip(&fact.input).zip(&spreads);
                let distance: f32 = pairs
                    .map(|((a, b), spread)| (a - b) * (a - b) / spread)
                    .sum();
                (distance, other)
            })
            .filter(|(distance, _)| *distance > 0.0)
            .collect();
        similar.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        similar.dedup();
        similar.truncate(SIMILAR);
        for _ in 0..times {
            let other = match similar.len() {
                0 => parent,
                count => similar[rng.below(count)].1,
            };
            let values = fact.input.iter().zip(&facts[other].input);
            let input = values.zip(spec.inputs).map(|((&own, &others), feature)| {
                if rng.unit() >= SWAPPED {
                    own
                } else if feature.kind == FeatureKind::Flag || rng.unit() < 0.5 {
                    others
                } else {
                    own + (others - own) * rng.unit()
                }
            });
            invented.push(Invented {
                input: input.collect(),
                parent,
            });
        }
    }
    invented
}

/// All facts and all invented inputs, with what the council says about them.
fn write_down(
    task: &Task,
    facts: &[EncodedSample],
    invented: &[Invented],
    voices: &[Voice],
    council: &[f32],
) -> Lessons {
    let said = |of: &dyn Fn(&Voice) -> Vec<f32>| {
        let mut sum = vec![0.0; task.spec.outputs.len()];
        for (voice, &weight) in voices
            .iter()
            .zip(council)
            .filter(|(_, weight)| **weight > 0.0)
        {
            add(&mut sum, &of(voice), weight);
        }
        sum
    };
    // What a law says is certain, whatever others make of it.
    let law = |input: &[f32]| {
        let mut laws = task.laws().iter();
        let law = laws.find(|(_, region)| region.contains(input));
        law.map(|(law, _)| task.spec.outputs.iter().zip(&law.expected))
            .map(|pairs| {
                pairs
                    .map(|(output, &value)| output.normalize(value))
                    .collect::<Vec<_>>()
            })
    };
    let mut samples = Vec::with_capacity(facts.len() + invented.len());
    for (at, fact) in facts.iter().enumerate() {
        let mut sample = fact.clone();
        if law(&fact.input).is_none() {
            let masters = said(&|voice| voice.facts[at].clone());
            for (target, said) in sample.target.iter_mut().zip(masters) {
                *target = TRUTH * *target + (1.0 - TRUTH) * said;
            }
        }
        samples.push(sample);
    }
    let mut parents: Vec<_> = (0..facts.len()).collect();
    let mut exam = Vec::new();
    for (at, one) in invented.iter().enumerate() {
        let target = law(&one.input).unwrap_or_else(|| said(&|voice| voice.invented[at].clone()));
        let sample = EncodedSample {
            input: one.input.clone(),
            target,
            stakes: facts[one.parent].stakes.clone(),
            origin: facts[one.parent].origin,
        };
        if at % 16 == 15 {
            exam.push(sample);
        } else {
            samples.push(sample);
            parents.push(one.parent);
        }
    }
    Lessons {
        samples,
        parents,
        cuts: Vec::new(),
        exam,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
    use crate::domain::{LabelSet, RawSample, SAMPLE_SPEC as SPEC, Source, TrainingSession};
    use crate::ports::{LawProver, Practice, Verdict};
    use crate::services::{BuildConfig, Built};
    use nemalite::domain::{Feature, Hidden, RawCase, RawGoal, RawLaw};
    use nemalite::goal::misses;
    use nemalite::law::{Law, at_least, at_most, is, is_not};

    const AUTO: FunctionSpec = FunctionSpec {
        hidden: Hidden::Grown,
        ..SPEC
    };

    fn builder() -> Builder<'static, SimpleMlpTrainer, LocalEvalRunner, BoundProver> {
        Builder {
            trainer: Box::leak(Box::default()),
            evaluator: Box::leak(Box::new(LocalEvalRunner::default())),
            prover: Box::leak(Box::default()),
            config: BuildConfig::default(),
        }
    }

    /// Machines and whether they broke down. That happens in two ranges of the load, with these chances
    /// inside and outside.
    fn outcomes(count: usize, seed: u64, chances: (f32, f32)) -> Vec<RawSample> {
        let mut rng = Rng::seeded(seed);
        (0..count)
            .map(|_| {
                let (load, idle) = (rng.between(0.0, 10.0), rng.unit() < 0.3);
                let chance = if breaks_down(load) {
                    chances.0
                } else {
                    chances.1
                };
                let broke = f32::from(u8::from(rng.unit() < chance));
                RawSample::new([load, f32::from(u8::from(idle))], [broke]).by(Source::Metric)
            })
            .collect()
    }

    fn breaks_down(load: f32) -> bool {
        (2.0..3.5).contains(&load) || load > 8.0
    }

    /// Facts from origins of these sizes. As many as the first number says are from nowhere.
    fn from_origins(sizes: &[usize]) -> Vec<EncodedSample> {
        let sizes = sizes.iter().enumerate();
        let origins = sizes.flat_map(|(origin, &size)| std::iter::repeat_n(origin as u64, size));
        let fact = |origin| EncodedSample {
            input: vec![0.0, 0.0],
            target: vec![1.0],
            stakes: Vec::new(),
            origin,
        };
        origins.map(fact).collect()
    }

    #[test]
    fn no_master_is_asked_about_an_origin_that_it_knows() {
        // As many parts as there are origins, if that's fewer than usual.
        for (sizes, folds) in [
            (&[0, 60, 50, 40][..], 3),
            (&[0, 30, 30], 2),
            (&[1, 40, 40, 1, 1, 1, 1, 1, 1, 1], 8),
        ] {
            let facts = from_origins(sizes);
            let (parts, dealt) = share_out(&facts, FOLDS, &mut Rng::seeded(3)).unwrap();
            assert_eq!(parts, folds, "{sizes:?}");
            let mut seen: Vec<_> = dealt.iter().map(|(fact, _)| *fact).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..facts.len()).collect::<Vec<_>>());
            for (fact, part) in &dealt {
                assert!(*part < parts);
                let origin = facts[*fact].origin;
                let same = dealt
                    .iter()
                    .filter(|(other, _)| facts[*other].origin == origin);
                assert!(origin == 0 || same.into_iter().all(|(_, other)| other == part));
            }
        }
        // One origin can't be kept apart from itself, and without any it's as if nobody had asked.
        for sizes in [&[0, 100][..], &[100]] {
            let (parts, dealt) =
                share_out(&from_origins(sizes), FOLDS, &mut Rng::seeded(3)).unwrap();
            assert_eq!((parts, dealt.len()), (FOLDS, 100));
        }
        // And nobody learns enough from 19 facts to be a master.
        assert!(share_out(&from_origins(&[0, 500, 10, 9]), FOLDS, &mut Rng::seeded(3)).is_none());
        assert!(share_out(&from_origins(&[0, 500, 10, 10]), FOLDS, &mut Rng::seeded(3)).is_some());
    }

    fn build(
        spec: FunctionSpec,
        laws: Vec<RawLaw>,
        goals: Vec<RawGoal>,
        facts: Vec<RawSample>,
    ) -> (Task, Built) {
        let case = |load: f32, expected: f32| RawCase {
            input: vec![load, 0.0],
            expected: vec![expected],
        };
        let task = Task::new(spec, [case(9.5, 1.0), case(5.5, 0.0)], laws).unwrap();
        let task = task.with_goals(goals).unwrap();
        let mut labels = LabelSet::default();
        for fact in facts {
            labels.observe(fact);
        }
        let built = builder()
            .build_watched(&task, &labels, &mut |_| {})
            .unwrap();
        (task, built)
    }

    fn says_yes(weights: &WeightArtifact, load: f32, idle: f32) -> bool {
        answer(weights, &[SPEC.inputs[0].normalize(load), idle])[0] > 0.5
    }

    /// The share of loads that these weights are wrong about.
    fn wrong(weights: &WeightArtifact) -> f32 {
        let loads = (0..1_000).map(|step| (step as f32 + 0.5) / 100.0);
        loads
            .filter(|&load| says_yes(weights, load, 0.0) != breaks_down(load))
            .count() as f32
            / 1_000.0
    }

    #[test]
    fn a_small_network_sees_steps_through_the_noise() {
        let facts = outcomes(700, 1, (0.8, 0.2));
        let (_, built) = build(AUTO, vec![], vec![], facts.clone());
        assert!(wrong(&built.weights) < 0.05, "{}", wrong(&built.weights));
        assert!(built.weights.shape.pieces > 0, "{}", built.weights.shape);
        // The same facts give the same network, in whatever order they come.
        let reversed = facts.into_iter().rev().collect();
        assert_eq!(
            build(AUTO, vec![], vec![], reversed).1.weights,
            built.weights
        );
    }

    /// The load is the number of a machine here, and each of a hundred machines has its own habits.
    #[test]
    fn a_network_tells_apart_what_is_next_to_each_other() {
        let is_bad = |machine: usize| machine * 7 % 11 < 4;
        let load = |machine: usize| machine as f32 / 10.0;
        let mut rng = Rng::seeded(7);
        let facts = (0..900).map(|at| {
            let (machine, idle) = (at * 13 % 100, f32::from(u8::from(rng.unit() < 0.5)));
            let broke = f32::from(u8::from(is_bad(machine)));
            RawSample::new([load(machine), idle], [broke]).by(Source::Metric)
        });
        let case = |machine: usize| RawCase {
            input: vec![load(machine), 0.0],
            expected: vec![f32::from(u8::from(is_bad(machine)))],
        };
        let task = Task::new(AUTO, [case(0), case(1), case(2)], []).unwrap();
        let mut labels = LabelSet::default();
        for fact in facts {
            labels.observe(fact);
        }
        let built = builder()
            .build_watched(&task, &labels, &mut |_| {})
            .unwrap();
        let wrong = (0..100)
            .filter(|&machine| says_yes(&built.weights, load(machine), 0.0) != is_bad(machine));
        assert!(wrong.count() <= 3, "{}", built.weights.shape);
        assert!(built.weights.shape.pieces > 32, "{}", built.weights.shape);
    }

    /// Counts how often a network practises.
    #[derive(Debug, Default)]
    struct Counting(SimpleMlpTrainer, AtomicUsize);

    impl ModelTrainer for Counting {
        fn secret(&self, spec: &FunctionSpec) -> Result<u64, crate::domain::LockedError> {
            self.0.secret(spec)
        }

        fn initialize_in(
            &self,
            spec: &FunctionSpec,
            shape: Shape,
            rng: &mut Rng,
        ) -> WeightArtifact {
            self.0.initialize_in(spec, shape, rng)
        }

        fn fit(
            &self,
            session: &mut TrainingSession,
            samples: &[EncodedSample],
        ) -> Result<f32, TrainError> {
            self.0.fit(session, samples)
        }

        fn step(
            &self,
            session: &mut TrainingSession,
            samples: &[EncodedSample],
        ) -> Result<f32, TrainError> {
            self.0.step(session, samples)
        }

        fn practise(
            &self,
            session: &mut TrainingSession,
            samples: &[EncodedSample],
            updates: usize,
        ) -> Result<(), TrainError> {
            self.0.practise(session, samples, updates)
        }

        fn practise_like(
            &self,
            session: &mut TrainingSession,
            samples: &[EncodedSample],
            practice: Practice,
        ) -> Result<(), TrainError> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.practise_like(session, samples, practice)
        }
    }

    /// If they are wrong about a case, whoever learns from them is, too, however often he tries.
    #[test]
    fn who_fails_gets_other_masters() {
        let practised = |attempts| {
            let trainer = Counting::default();
            let builder = Builder {
                trainer: &trainer,
                evaluator: &LocalEvalRunner::default(),
                prover: &BoundProver::default(),
                config: BuildConfig {
                    attempts,
                    ..BuildConfig::default()
                },
            };
            // Nothing breaks down in the middle.
            let case = RawCase {
                input: vec![5.5, 0.0],
                expected: vec![1.0],
            };
            let task = Task::new(SPEC, [case], []).unwrap();
            let mut labels = LabelSet::default();
            for fact in outcomes(100, 1, (1.0, 0.0)) {
                labels.observe(fact);
            }
            assert!(builder.build(&task, &labels).is_err());
            trainer.1.load(Ordering::Relaxed)
        };
        let networks = NETWORKS.len() * FOLDS;
        assert_eq!(practised(1), networks + 1);
        assert_eq!(practised(2), 2 * (networks + 1));
    }

    #[test]
    fn a_network_of_a_fixed_size_keeps_it() {
        let (_, built) = build(SPEC, vec![], vec![], outcomes(700, 1, (0.8, 0.2)));
        assert_eq!(built.weights.shape, SPEC.shape());
        assert!(wrong(&built.weights) < 0.12, "{}", wrong(&built.weights));
    }

    /// What really happens can contradict a law. The law still holds, everywhere.
    #[test]
    fn laws_are_built_in_whatever_the_facts_say() {
        let laws: Vec<RawLaw> = vec![
            Law::when(is("idle")).returns(false).into(),
            Law::when(at_least("load", 9.0))
                .and(is_not("idle"))
                .returns(true)
                .into(),
            Law::when(at_least("load", 2.5))
                .and(at_most("load", 3.0))
                .returns(false)
                .into(),
        ];
        let (task, built) = build(AUTO, laws, vec![], outcomes(400, 2, (0.9, 0.1)));
        for (law, region) in task.laws() {
            let verdict = BoundProver { max_regions: 1 }.prove(&AUTO, &built.weights, law, region);
            assert_eq!(verdict, Verdict::Proven, "{law}");
        }
        // Next to a law, the facts decide.
        assert!(says_yes(&built.weights, 2.2, 0.0) && !says_yes(&built.weights, 2.5, 0.0));
        assert!(!says_yes(&built.weights, 3.0, 0.0) && says_yes(&built.weights, 3.3, 0.0));
        assert!(
            wrong(&built.weights) < 0.05 + 0.05,
            "{}",
            wrong(&built.weights)
        );
    }

    #[test]
    fn a_limit_holds_for_facts_that_nobody_has_seen() {
        let goal = misses().at_most(0.1).named("few_misses");
        let (_, built) = build(AUTO, vec![], vec![goal], outcomes(1_500, 3, (0.95, 0.02)));
        assert!(
            built.goals.iter().all(|goal| goal.is_met()),
            "{:?}",
            built.goals
        );
        let new = outcomes(4_000, 4, (0.95, 0.02));
        let broke: Vec<_> = new.iter().filter(|one| one.target[0] > 0.5).collect();
        let missed = broke
            .iter()
            .filter(|one| !says_yes(&built.weights, one.input[0], one.input[1]));
        let share = missed.count() as f32 / broke.len() as f32;
        assert!(share < 0.1, "{share}");
    }

    #[test]
    fn numbers_are_learned_as_well() {
        const TEMPERATURE: &[Feature] = &[Feature::range("temperature", 0.0, 100.0)];
        let spec = FunctionSpec {
            outputs: TEMPERATURE,
            activation: Activation::Identity,
            ..AUTO
        };
        let truth = |load: f32| if load > 6.0 { 80.0 } else { 20.0 + 5.0 * load };
        let mut rng = Rng::seeded(6);
        let facts = (0..500).map(|_| {
            let load = rng.between(0.0, 10.0);
            RawSample::new([load, 0.0], [truth(load) + rng.between(-10.0, 10.0)]).by(Source::Metric)
        });
        let task = Task::new(spec, [], []).unwrap_or_else(|_| {
            let case = |load: f32| RawCase {
                input: vec![load, 0.0],
                expected: vec![truth(load)],
            };
            Task::new(spec, [case(9.0), case(1.0)], []).unwrap()
        });
        let encoded: Vec<_> = facts.map(|fact| fact.encode(&spec).unwrap()).collect();
        let builder = builder();
        let lessons = builder
            .ask_masters(&task, &encoded, FOLDS, 1)
            .unwrap()
            .unwrap();
        let habits = Habits::first(&spec);
        let habits = builder
            .smallest_that_understands(&task, &lessons, habits, 1)
            .unwrap();
        let mut pupil = Apprentice::new(builder.trainer, &task, &lessons.samples, habits, 1);
        let weights = pupil.listen(&lessons.samples, 1).unwrap();
        let off = (0..100).map(|step| {
            let load = (step as f32 + 0.5) / 10.0;
            let said = answer(&weights, &[spec.inputs[0].normalize(load), 0.0])[0];
            (spec.outputs[0].denormalize(said) - truth(load)).abs()
        });
        let off = off.sum::<f32>() / 100.0;
        // The noise alone is 5 degrees on average.
        assert!(off < 2.0, "{off}");
    }

    #[test]
    fn a_few_facts_are_not_enough() {
        let facts = outcomes(ENOUGH - 1, 5, (1.0, 0.0));
        let encoded: Vec<_> = facts.iter().map(|one| one.encode(&AUTO).unwrap()).collect();
        let case = RawCase {
            input: vec![0.0, 0.0],
            expected: vec![0.0],
        };
        let task = Task::new(AUTO, [case], []).unwrap();
        assert!(
            builder()
                .ask_masters(&task, &encoded, FOLDS, 1)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn whoever_is_wrong_about_everything_gets_no_say() {
        let facts: Vec<_> = (0..50)
            .map(|at| EncodedSample {
                input: vec![],
                target: vec![f32::from(u8::from(at % 2 == 0))],
                stakes: vec![],
                origin: 0,
            })
            .collect();
        let voice = |sure: f32| Voice {
            facts: (facts.iter())
                .map(|fact| vec![0.5 + sure * (fact.target[0] - 0.5)])
                .collect(),
            invented: vec![],
        };
        let council = council(
            Activation::Sigmoid,
            &[voice(-0.9), voice(0.8), voice(0.0)],
            &facts,
        );
        assert_eq!(council, [0.0, 1.0, 0.0]);
    }
}
