use nemalite::domain::{Activation, Asked, RawGoal};
use nemalite::goal::Aim;
use nemalite::inference::{exp, ln, sigmoid};
use nemalite::macro_support::likeliest;
use nemalite::{FunctionSpec, WeightArtifact};

use crate::domain::measured::{Tally, Total, size_of};
use crate::domain::{EncodedSample, Measured, Origins, RawSample, Stake, Task};
use crate::ports::TrainError;

/// Rounds of changing the stakes and teaching everybody again.
const ROUNDS: usize = 4;
/// Steps of looking for stakes between two rounds. They only move the line between yes and no, so
/// they are cheap.
const STEPS: usize = 200;
/// How far a line is from the last answer if all of them are on one side. More than rounding can make up for.
const BEYOND: f32 = 0.01;
/// The smallest step towards a limit. Even if only a single label is in the way, the price starts far from
/// where it makes a difference.
const HASTE: f64 = 0.25;
/// How much an ordinary mistake counts next to what is minimized.
const COMMON_SENSE: f64 = 0.1;
/// Furthest that an answer may lean to one side. It turns "50:50" into "1 in 160,000".
const FURTHEST: f32 = 12.0;

/// What is at stake with every label. Empty if it is the same with all.
pub(super) type Stakes = Vec<Vec<Stake>>;

/// Finds out what has to be at stake with each label for a network to reach its goals.
///
/// A network learns from a smooth loss, and goals are anything but smooth. What they have in common
/// is a price: every wrong yes and every wrong no moves each metric by some amount. The network leans
/// away from the more expensive mistake, by the logarithm of how much more it costs. For what is
/// minimized the price is known. For a limit it rises until the limit is kept.
///
/// If a mistake costs the same whatever the input is, all answers lean by the same amount. That's nothing
/// to learn: it is enough to move the line between yes and no (see "The foundations of cost-sensitive
/// learning", Elkan, 2001). Otherwise the networks learn again.
///
/// Labels are only graded by networks that haven't seen them, one per exam.
pub(super) struct Balancer<'a> {
    task: &'a Task,
    /// In natural units, as corrected by the laws.
    samples: &'a [RawSample],
    /// The same in network units. If something is at stake already, it's how much each label counts.
    encoded: &'a [EncodedSample],
    /// How much each label has to say about whether a goal is reached. Empty if it's the same for all.
    say: &'a [f32],
    /// Positions of the labels in each exam.
    exams: Vec<Vec<usize>>,
    origins: Origins,
    /// Exactly one of several flags is set, so an answer is the likeliest of them.
    is_choice: bool,
    /// What mistakes do to the terms of all goals: per label, output and term.
    swings: Vec<Swing>,
}

/// What a wrong answer does to one term of a goal, compared with the right one.
#[derive(Clone, Copy, Debug, Default)]
struct Swing {
    /// No in place of yes.
    miss: Total,
    /// Yes in place of no.
    alarm: Total,
}

/// Wrong answers to labels that a network hasn't seen. Goals can make them more, and that shouldn't go
/// unnoticed: a function that always says yes doesn't miss anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mistakes {
    pub count: usize,
    /// What networks get wrong that don't care about the goals.
    pub without_goals: usize,
    pub labels: usize,
}

/// Stakes, and what networks have made of the goals with them.
#[derive(Clone, Debug)]
pub(super) struct Balanced {
    pub(super) stakes: Stakes,
    pub(super) measured: Vec<Measured>,
    pub(super) mistakes: Mistakes,
    /// How many labels got a yes in the exams, per output. Empty if nothing was at stake, or if answers
    /// aren't yes or no.
    yes: Vec<usize>,
}

/// The smaller the better, and the first difference decides.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
struct Score {
    /// How far limits were missed.
    excess: f64,
    /// What should be small.
    objective: f64,
    mistakes: usize,
}

/// Teaches the network of one exam, by its number, from the lessons and from where it stands.
pub(super) type Teach<'a> = dyn FnMut(usize, &[EncodedSample], Option<&WeightArtifact>) -> Result<WeightArtifact, TrainError>
    + 'a;

impl<'a> Balancer<'a> {
    pub(super) fn new(
        task: &'a Task,
        samples: &'a [RawSample],
        encoded: &'a [EncodedSample],
        say: &'a [f32],
        exams: Vec<Vec<usize>>,
    ) -> Self {
        let mut balancer = Self {
            task,
            samples,
            encoded,
            say,
            exams,
            origins: Origins::of(encoded),
            is_choice: is_choice(&task.spec, samples),
            swings: Vec::new(),
        };
        balancer.swings = balancer.all_swings();
        balancer
    }

    /// Teaches and changes the stakes in turns, and returns what worked best.
    ///
    /// `start` has networks that know something already, and what was at stake for them.
    pub(super) fn balance(
        &self,
        start: Option<(Vec<WeightArtifact>, Stakes)>,
        teach: &mut Teach<'_>,
    ) -> Result<Balanced, TrainError> {
        let (mut networks, mut stakes) = match start {
            Some((networks, stakes)) => (networks, stakes),
            None => (self.teach_all(None, &Stakes::new(), teach)?, Stakes::new()),
        };
        // How much of each limit may be used up. Less if it turned out to be tight.
        let mut allowed = vec![1.0; self.goals().len()];
        let mut best: Option<(Score, Balanced)> = None;
        let mut without_goals = 0;
        // Whether everything has come out as the search said, so that another one would say the same.
        let mut is_settled = false;
        for round in 0.. {
            let logits = self.sit_exams(&networks);
            let (measured, totals) = self.measure(&logits, &Stakes::new(), size_of(&networks[0]));
            let mistakes = self.mistakes(&logits, &Stakes::new());
            let score = score(&measured, mistakes);
            if round == 0 {
                without_goals = mistakes;
            }
            for (allowed, measured) in allowed.iter_mut().zip(&measured) {
                if round > 0 && !measured.is_met() {
                    *allowed *= 0.8;
                }
            }
            let is_enough = score.excess == 0.0 && !self.has_objective();
            if (best.as_ref()).is_none_or(|(record, _)| score < *record) {
                let balanced = Balanced {
                    stakes: stakes.clone(),
                    measured,
                    mistakes: Mistakes {
                        count: mistakes,
                        without_goals,
                        labels: self.judged(&logits),
                    },
                    yes: if stakes.is_empty() {
                        Vec::new()
                    } else {
                        self.count_yes(&logits)
                    },
                };
                best = Some((score, balanced));
            }
            if round == ROUNDS || is_settled || (round == 0 && is_enough) {
                break;
            }
            let new = self.search(&logits, &stakes, totals, &allowed, size_of(&networks[0]));
            if let Some(leans) = same_for_all(&stakes, &new) {
                networks.iter_mut().for_each(|one| lean(one, &leans));
                is_settled = true;
            } else {
                networks = self.teach_all(Some(&networks), &new, teach)?;
            }
            stakes = new;
        }
        Ok(best.expect("there was a round").1)
    }

    /// Labels with a yes for each output. Empty if an answer is a number or one of several options.
    fn count_yes(&self, logits: &[Option<Vec<f32>>]) -> Vec<usize> {
        if self.is_numeric() || self.is_choice {
            return Vec::new();
        }
        let outputs = 0..self.task.spec.outputs.len();
        outputs
            .map(|output| {
                let answers = logits.iter().flatten();
                answers.filter(|logits| logits[output] > 0.0).count()
            })
            .collect()
    }

    /// Lets a network that has seen all labels say yes to as many of them as those did that were
    /// graded.
    ///
    /// Every network draws its line at a slightly different place. Somewhere close to it is enough for most
    /// purposes, but a limit was only measured for the line in the exams. Where that is for another network,
    /// the inputs tell without their labels.
    pub(super) fn settle(&self, balanced: &Balanced, weights: &mut WeightArtifact) {
        let everybody_sat = self.exams.iter().map(Vec::len).sum::<usize>() == self.encoded.len();
        if balanced.yes.is_empty() || !everybody_sat {
            return;
        }
        let answers: Vec<_> = (self.encoded.iter())
            .map(|sample| logits(weights, sample))
            .collect();
        let leans: Vec<_> = (balanced.yes.iter().enumerate())
            .map(|(output, &yes)| -line(answers.iter().map(|answer| answer[output]), yes))
            .collect();
        lean(weights, &leans);
    }

    /// All labels, with what is at stake.
    pub(super) fn staked(&self, stakes: &Stakes) -> Vec<EncodedSample> {
        let all = 0..self.encoded.len();
        all.map(|i| self.with_stakes(i, stakes)).collect()
    }

    /// What a network that may have seen all labels makes of the goals.
    pub(super) fn measure_seen(&self, weights: &WeightArtifact) -> Vec<Measured> {
        let everything: Vec<_> = (0..self.encoded.len())
            .map(|i| Some(logits(weights, &self.encoded[i])))
            .collect();
        self.measure(&everything, &Stakes::new(), size_of(weights))
            .0
    }

    fn goals(&self) -> &'a [RawGoal] {
        self.task.goals()
    }

    fn has_objective(&self) -> bool {
        self.goals().iter().any(|goal| !goal.is_limit())
    }

    fn is_numeric(&self) -> bool {
        self.task.spec.activation == Activation::Identity
    }

    fn with_stakes(&self, i: usize, stakes: &Stakes) -> EncodedSample {
        let mut sample = self.encoded[i].clone();
        if let Some(stakes) = stakes.get(i) {
            let counts = std::mem::replace(&mut sample.stakes, stakes.clone());
            for (stake, count) in sample.stakes.iter_mut().zip(counts) {
                stake.weight *= count.weight;
            }
        }
        sample
    }

    fn teach_all(
        &self,
        networks: Option<&[WeightArtifact]>,
        stakes: &Stakes,
        teach: &mut Teach<'_>,
    ) -> Result<Vec<WeightArtifact>, TrainError> {
        (self.exams.iter().enumerate())
            .map(|(fold, exam)| {
                let mut is_lesson = vec![true; self.encoded.len()];
                // Somebody with a single label has to learn from it and be graded on it.
                if self.encoded.len() > 1 {
                    exam.iter().for_each(|&i| is_lesson[i] = false);
                }
                let lessons: Vec<_> = (0..self.encoded.len())
                    .filter(|&i| is_lesson[i])
                    .map(|i| self.with_stakes(i, stakes))
                    .collect();
                teach(fold, &lessons, networks.map(|networks| &networks[fold]))
            })
            .collect()
    }

    /// What each label gets from the network that hasn't seen it.
    fn sit_exams(&self, networks: &[WeightArtifact]) -> Vec<Option<Vec<f32>>> {
        let mut answers = vec![None; self.encoded.len()];
        for (weights, exam) in networks.iter().zip(&self.exams) {
            for &i in exam {
                answers[i] = Some(logits(weights, &self.encoded[i]));
            }
        }
        answers
    }

    fn answer(&self, logits: &[f32], stakes: Option<&Vec<Stake>>) -> Vec<f32> {
        answer(&self.task.spec, logits, stakes)
    }

    /// Measures all goals, and returns the sums behind them as well.
    fn measure(
        &self,
        logits: &[Option<Vec<f32>>],
        leaning: &Stakes,
        bytes: usize,
    ) -> (Vec<Measured>, Vec<Vec<Total>>) {
        let inputs = self.task.spec.inputs;
        let mut tallies: Vec<_> = (self.goals().iter())
            .map(|goal| Tally::new(goal, &self.origins))
            .collect();
        for (i, logits) in logits.iter().enumerate() {
            let Some(logits) = logits else { continue };
            let answer = self.answer(logits, leaning.get(i));
            let RawSample { input, target, .. } = &self.samples[i];
            let origin = self.origins.number_of(i);
            for (goal, tally) in self.goals().iter().zip(&mut tallies) {
                for (k, term) in goal.terms.iter().enumerate() {
                    let (amount, whole) = term.judge(inputs, input, target, &answer);
                    let say = self.say.get(i).copied().unwrap_or(1.0);
                    tally.add(k, origin, (say * amount, say * whole));
                }
            }
        }
        let totals: Vec<_> = tallies.into_iter().map(Tally::totals).collect();
        let measured = (self.goals().iter().zip(&totals))
            .map(|(goal, totals)| {
                let mut measured = Measured::from_totals(goal, bytes, totals);
                if !self.say.is_empty() {
                    // They aren't numbers of labels anymore.
                    measured.counts = None;
                }
                measured
            })
            .collect();
        (measured, totals)
    }

    /// Labels that [`mistakes`](Self::mistakes) looks at.
    fn judged(&self, logits: &[Option<Vec<f32>>]) -> usize {
        let most = self.say.iter().copied().fold(1.0, f32::max);
        let has_say = |i: &usize| self.say.get(*i).is_none_or(|say| *say == most);
        (0..logits.len())
            .filter(has_say)
            .filter(|&i| logits[i].is_some())
            .count()
    }

    fn mistakes(&self, logits: &[Option<Vec<f32>>], leaning: &Stakes) -> usize {
        if self.is_numeric() {
            return 0;
        }
        let most = self.say.iter().copied().fold(1.0, f32::max);
        (logits.iter().enumerate())
            // If some know better than others, only they can tell what is a mistake.
            .filter(|(i, _)| self.say.get(*i).is_none_or(|say| *say == most))
            .filter(|(i, logits)| {
                let Some(logits) = logits else { return false };
                let answer = self.answer(logits, leaning.get(*i));
                is_wrong(self.is_choice, &answer, &self.samples[*i].target)
            })
            .count()
    }

    /// Looks for the prices of all limits with the answers as they are, only leaning differently. The
    /// networks haven't learned with the new stakes yet, but this is close to what they'll do.
    fn search(
        &self,
        logits: &[Option<Vec<f32>>],
        before: &Stakes,
        mut totals: Vec<Vec<Total>>,
        allowed: &[f64],
        bytes: usize,
    ) -> Stakes {
        if self.is_numeric() {
            return self.stakes(&vec![1.0; self.goals().len()], &totals);
        }
        // What they would say if nothing was at stake.
        let plain: Vec<_> = (logits.iter().enumerate())
            .map(|(i, logits)| {
                let mut logits = logits.clone()?;
                for (logit, stake) in logits.iter_mut().zip(before.get(i).into_iter().flatten()) {
                    *logit -= stake.lean;
                }
                Some(logits)
            })
            .collect();

        // As powers of two, starting with next to nothing.
        let mut prices = vec![-6.0_f64; self.goals().len()];
        let mut best: Option<(Score, Stakes)> = None;
        let mut pace = 1.0;
        for step in 0..=STEPS {
            let scales: Vec<_> = (self.goals().iter().zip(&prices))
                .map(|(goal, &price)| match goal.is_limit() {
                    true if step == 0 => 0.0,
                    true => f64::from(exp((price * std::f64::consts::LN_2) as f32)),
                    false => 1.0,
                })
                .collect();
            let stakes = self.stakes(&scales, &totals);
            let mut measured;
            (measured, totals) = self.measure(&plain, &stakes, bytes);
            for (measured, &allowed) in measured.iter_mut().zip(allowed) {
                measured.tighten(allowed);
            }
            let score = score(&measured, self.mistakes(&plain, &stakes));
            if (best.as_ref()).is_none_or(|(record, _)| score < *record) {
                best = Some((score, stakes));
            }
            for (price, measured) in prices.iter_mut().zip(&measured) {
                let excess = measured.excess();
                let change = if excess > 0.0 {
                    excess.clamp(HASTE, 1.0)
                } else {
                    excess.max(-1.0)
                };
                *price = (*price + pace * change).clamp(-8.0, 16.0);
            }
            pace = (0.97 * pace).max(0.02);
        }
        best.expect("there was a step").1
    }

    /// What is at stake with each label if the goals have these prices.
    fn stakes(&self, scales: &[f64], totals: &[Vec<Total>]) -> Stakes {
        let outputs = self.task.spec.outputs.len();
        let common = if self.has_objective() {
            COMMON_SENSE
        } else {
            1.0
        };
        let mut costs = vec![[common; 2]; self.samples.len() * outputs];
        // What is minimized is one sum, whether it was written as one goal or as several.
        let mut objective = vec![[0.0; 2]; costs.len()];
        let terms_of_all: usize = self.goals().iter().map(|goal| goal.terms.len()).sum();
        let mut offset = 0;
        for ((goal, totals), scale) in self.goals().iter().zip(totals).zip(scales) {
            let good = matches!(goal.aim, Aim::AtLeast(_) | Aim::Maximize);
            let sign = if good { -1.0 } else { 1.0 };
            // By how much each mistake moves the metric.
            let moves: Vec<[f64; 2]> = (self.swings.chunks_exact(terms_of_all.max(1)))
                .map(|swings| {
                    let mut moved = [0.0; 2];
                    for (k, (term, total)) in goal.terms.iter().zip(totals).enumerate() {
                        if total.whole == 0.0 {
                            continue;
                        }
                        let swing = &swings[offset + k];
                        let factor = sign * f64::from(term.factor) / total.whole;
                        for (moved, change) in moved.iter_mut().zip([swing.miss, swing.alarm]) {
                            *moved += factor * (change.amount - total.ratio() * change.whole);
                        }
                    }
                    moved
                })
                .collect();
            offset += goal.terms.len();
            if goal.is_limit() {
                charge(&mut costs, &moves, *scale);
            } else {
                for (sum, moved) in objective.iter_mut().flatten().zip(moves.iter().flatten()) {
                    *sum += moved;
                }
            }
        }
        charge(&mut costs, &objective, 1.0);

        // If a goal likes a mistake, the labels still win in the end.
        let costs: Vec<_> = (costs.into_iter())
            .map(|cost| cost.map(|one| one.max(0.01 * common)))
            .collect();
        let mean = costs.iter().map(|[miss, alarm]| miss + alarm).sum::<f64>() / costs.len() as f64;
        let stakes: Vec<_> = (costs.iter())
            .map(|[miss, alarm]| Stake {
                // Rounded, because the functions behind a metric may use the math of the platform,
                // which differs in the last digit.
                weight: rounded((((miss + alarm) / mean) as f32).clamp(0.05, 20.0)),
                lean: if self.is_numeric() {
                    0.0
                } else {
                    rounded(ln((miss / alarm) as f32).clamp(-FURTHEST, FURTHEST))
                },
            })
            .collect();
        stakes.chunks_exact(outputs).map(<[_]>::to_vec).collect()
    }

    fn all_swings(&self) -> Vec<Swing> {
        let outputs = self.task.spec.outputs.len();
        let mut swings = Vec::new();
        for sample in self.samples {
            for output in 0..outputs {
                // Pairs of what is right and what is said by mistake.
                let (misses, alarms) = self.mistakes_with(sample, output);
                for term in self.goals().iter().flat_map(|goal| &goal.terms) {
                    let swing = |mistakes: &[(Vec<f32>, Vec<f32>)]| {
                        let mut sum = Total::default();
                        let inputs = self.task.spec.inputs;
                        for (right, wrong) in mistakes {
                            let (amount, whole) = term.judge(inputs, &sample.input, right, wrong);
                            let usual = term.judge(inputs, &sample.input, right, right);
                            sum.add((amount - usual.0, whole - usual.1));
                        }
                        sum.amount /= mistakes.len() as f64;
                        sum.whole /= mistakes.len() as f64;
                        sum
                    };
                    swings.push(Swing {
                        miss: swing(&misses),
                        alarm: swing(&alarms),
                    });
                }
            }
        }
        swings
    }

    /// Everything that could go wrong with one output for this input, whatever is right: first a no
    /// that should be a yes, then a yes that should be a no.
    #[allow(clippy::type_complexity)]
    fn mistakes_with(
        &self,
        sample: &RawSample,
        output: usize,
    ) -> (Vec<(Vec<f32>, Vec<f32>)>, Vec<(Vec<f32>, Vec<f32>)>) {
        let outputs = sample.target.len();
        if self.is_numeric() {
            // Too low and too high by a tenth of what is possible, or by one.
            let feature = &self.task.spec.outputs[output];
            let step = (feature.denormalize(0.2) - feature.denormalize(0.0)).abs();
            let off = |by: f32| {
                let mut wrong = sample.target.clone();
                wrong[output] += by;
                vec![(sample.target.clone(), wrong)]
            };
            return (off(-step), off(step));
        }
        if self.is_choice {
            let only = |set: usize| {
                (0..outputs)
                    .map(|i| f32::from(u8::from(i == set)))
                    .collect()
            };
            let others = || (0..outputs).filter(|&other| other != output);
            return (
                others().map(|other| (only(output), only(other))).collect(),
                others().map(|other| (only(other), only(output))).collect(),
            );
        }
        let with = |value: f32| {
            let mut flags = sample.target.clone();
            flags[output] = value;
            flags
        };
        (vec![(with(1.0), with(0.0))], vec![(with(0.0), with(1.0))])
    }
}

/// How much further each output has to lean if that is the same for all labels, and nothing but that changes.
fn same_for_all(before: &Stakes, after: &Stakes) -> Option<Vec<f32>> {
    let uniform = |stakes: &Stakes| -> Option<Vec<f32>> {
        let first = stakes.first()?;
        let is_same = stakes.iter().all(|one| one == first);
        let is_even = first.iter().all(|stake| stake.weight == 1.0);
        (is_same && is_even).then(|| first.iter().map(|stake| stake.lean).collect())
    };
    let after = uniform(after)?;
    let before = match before.is_empty() {
        true => vec![0.0; after.len()],
        false => uniform(before)?,
    };
    Some((after.iter().zip(before)).map(|(a, b)| a - b).collect())
}

/// Moves the line between yes and no of every output.
fn lean(weights: &mut WeightArtifact, leans: &[f32]) {
    // The biases of the last layer are the last parameters.
    let start = weights.params.len() - leans.len();
    for (bias, lean) in weights.params[start..].iter_mut().zip(leans) {
        *bias += lean;
    }
}

/// The line for which the number of these above it is closest to `count`. Zero if it's as good as any other,
/// and otherwise in the middle between two of them, or a little beyond all.
fn line(logits: impl Iterator<Item = f32>, count: usize) -> f32 {
    let mut logits: Vec<_> = logits.collect();
    logits.sort_by(|a, b| b.total_cmp(a));
    let above = |line: f32| logits.partition_point(|logit| *logit > line);
    let mut best = (above(0.0).abs_diff(count), 0.0);
    for (i, pair) in logits.windows(2).enumerate() {
        let line = pair[0] + 0.5 * (pair[1] - pair[0]);
        let off = (i + 1).abs_diff(count);
        // Between equal ones there's no line.
        if pair[0] > line && off < best.0 {
            best = (off, line);
        }
    }
    if let (Some(highest), Some(lowest)) = (logits.first(), logits.last()) {
        for (above, line) in [(0, highest + BEYOND), (logits.len(), lowest - BEYOND)] {
            let off = above.abs_diff(count);
            if off < best.0 {
                best = (off, line);
            }
        }
    }
    best.1
}

/// How weights do on these labels: first how far they miss limits, then what should be small. The less
/// the better. Always the same for a task without goals.
#[cfg(any(test, feature = "online-tuning"))]
pub(super) fn standing<'a>(
    task: &Task,
    weights: &WeightArtifact,
    samples: impl IntoIterator<Item = &'a RawSample> + Clone,
) -> (f64, f64) {
    let spec = &task.spec;
    let answered: Vec<_> = (samples.into_iter())
        .filter_map(|sample| {
            let sample = task.overrule(sample);
            let encoded = sample.encode(spec).ok()?;
            let answer = answer(spec, &logits(weights, &encoded), None);
            Some((sample, answer))
        })
        .collect();
    let measured = task.goals().iter().map(|goal| {
        let pairs = answered
            .iter()
            .map(|(sample, answer)| (sample, &answer[..]));
        // This compares networks on the same labels. Nobody promises anything.
        Measured::of(goal, spec, size_of(weights), pairs).on_average()
    });
    let score = score(&measured.collect::<Vec<_>>(), 0);
    (score.excess, score.objective)
}

/// Whether an answer is the likeliest of several flags. If the function doesn't say, it is if exactly one of
/// them is set in every label.
pub(super) fn is_choice(spec: &FunctionSpec, samples: &[RawSample]) -> bool {
    match spec.asked {
        Asked::Largest => return true,
        Asked::YesOrNo => return false,
        Asked::Values => {}
    }
    let set = |sample: &RawSample| sample.target.iter().filter(|flag| **flag > 0.5).count();
    let mut samples = samples.iter();
    samples.all(|sample| sample.target.len() > 1 && set(sample) == 1)
}

/// Whether an answer made of flags is another one than the label.
pub(super) fn is_wrong(is_choice: bool, answer: &[f32], target: &[f32]) -> bool {
    if is_choice {
        target[likeliest(answer)] < 0.5
    } else {
        (answer.iter().zip(target)).any(|(a, t)| (*a > 0.5) != (*t > 0.5))
    }
}

/// An answer in natural units, if it leaned a little more to one side.
pub(super) fn answer(spec: &FunctionSpec, logits: &[f32], stakes: Option<&Vec<Stake>>) -> Vec<f32> {
    (logits.iter().zip(spec.outputs).enumerate())
        .map(|(output, (&logit, feature))| {
            let lean = stakes.map_or(0.0, |stakes| stakes[output].lean);
            match spec.activation {
                Activation::Sigmoid => sigmoid(logit + lean),
                Activation::Identity => feature.denormalize(logit),
            }
        })
        .collect()
}

/// Adds what mistakes do to a goal at this price, which means the same whatever the goal is measured in.
fn charge(costs: &mut [[f64; 2]], moves: &[[f64; 2]], price: f64) {
    let size = moves.iter().flatten().map(|one| one.abs()).sum::<f64>();
    if size > 0.0 {
        let scale = price * moves.len() as f64 / size;
        for (cost, moved) in costs.iter_mut().flatten().zip(moves.iter().flatten()) {
            *cost += scale * moved;
        }
    }
}

fn score(measured: &[Measured], mistakes: usize) -> Score {
    let objective = measured.iter().map(|measured| match measured.aim {
        _ if measured.value.is_nan() => 0.0,
        Aim::Minimize => measured.value,
        Aim::Maximize => -measured.value,
        Aim::AtMost(_) | Aim::AtLeast(_) => 0.0,
    });
    Score {
        excess: measured.iter().map(|one| one.excess().max(0.0)).sum(),
        objective: objective.sum(),
        mistakes,
    }
}

/// To a thousandth, which no network can tell apart.
fn rounded(value: f32) -> f32 {
    (value * 1024.0).round() / 1024.0
}

pub(super) fn logits(weights: &WeightArtifact, sample: &EncodedSample) -> Vec<f32> {
    let mut hidden = vec![0.0; weights.shape.hidden];
    let mut logits = vec![0.0; weights.shape.outputs];
    (weights.network()).logits(&sample.input, &mut hidden, &mut logits);
    logits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
    use crate::domain::{InputSampler, LabelSet, Rng, SAMPLE_SPEC as SPEC, TrainingSession};
    use crate::ports::ModelTrainer;
    use crate::services::{BuildConfig, BuildError, Builder, Built};
    use nemalite::Feature;
    use nemalite::domain::{FeatureRow, Hidden, RawCase};
    use nemalite::goal::{Goal, bytes, error, false_alarms, mean, misses, share};
    use nemalite::law::{Law, is};
    use nemalite::{FeatureDecode, FeatureEncode};

    /// Overloaded above 6, but the ones who labelled them weren't sure between 5 and 7.
    fn unsure(count: usize) -> LabelSet {
        unsure_as(count, 0)
    }

    fn unsure_as(count: usize, seed: u64) -> LabelSet {
        let mut rng = Rng::seeded(11 + seed);
        let mut labels = LabelSet::default();
        for input in InputSampler::seeded(5 + seed).random(&SPEC, count) {
            let load = input[0] + rng.between(-1.0, 1.0);
            let overloaded = load > 6.0 && input[1] == 0.0;
            labels.insert(RawSample::new(input, [f32::from(u8::from(overloaded))]));
        }
        labels
    }

    fn task(hidden: Hidden, goals: Vec<Goal<bool>>) -> Task {
        let case = |load: f32, expected: f32| RawCase {
            input: vec![load, 0.0],
            expected: vec![expected],
        };
        let spec = FunctionSpec { hidden, ..SPEC };
        let law = Law::when(is("idle")).returns(false).into();
        let names = ["first", "second", "third"];
        let goals = names.into_iter().zip(goals);
        Task::new(spec, [case(9.5, 1.0), case(1.0, 0.0)], [law])
            .and_then(|task| task.with_goals(goals.map(|(name, goal)| goal.named(name))))
            .unwrap()
    }

    fn build(task: &Task, labels: &LabelSet) -> Result<Built, BuildError> {
        Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        }
        .build_watched(task, labels, &mut |_| {})
    }

    /// Load from which a machine that isn't idle counts as overloaded.
    fn border(built: &Built) -> f32 {
        let yes = |load: &f32| {
            let sample = RawSample::new([*load, 0.0], [0.0]).encode(&SPEC).unwrap();
            logits(&built.weights, &sample)[0] > 0.0
        };
        let loads = (0..=1000).map(|i| i as f32 / 100.0);
        loads.into_iter().find(yes).unwrap_or(10.0)
    }

    #[test]
    fn the_border_moves_away_from_the_expensive_mistake() {
        for hidden in [SPEC.hidden, Hidden::Grown] {
            let labels = unsure(600);
            let build = |goals| build(&task(hidden, goals), &labels).unwrap();
            let usual = border(&build(vec![]));
            assert!((5.6..6.4).contains(&usual), "{usual}");

            let careful = build(vec![misses().at_most(0.03)]);
            assert!(border(&careful) < usual - 0.3, "{}", border(&careful));
            assert!(careful.goals[0].is_met());
            let mistakes = careful.mistakes.unwrap();
            let Mistakes {
                count,
                without_goals,
                labels,
            } = mistakes;
            // A grown network can be better than the scouts were, goals or not.
            assert!(count + 5 > without_goals, "{count} {without_goals}");
            assert_eq!(labels, 600);

            let calm = build(vec![false_alarms().at_most(0.01)]);
            assert!(border(&calm) > usual + 0.3, "{}", border(&calm));

            // Ten times as bad, so it's worth it as long as one in ten is right.
            let priced = build(vec![(misses() * 10.0 + false_alarms()).minimize()]);
            assert!(border(&priced) < usual - 0.2, "{}", border(&priced));
        }
    }

    #[test]
    fn goals_that_are_met_anyway_change_nothing() {
        let labels = unsure(300);
        let plain = build(&task(SPEC.hidden, vec![]), &labels).unwrap();
        let easy = vec![misses().at_most(0.5), bytes().at_most(1000.0)];
        let built = build(&task(SPEC.hidden, easy), &labels).unwrap();
        assert_eq!(built.weights, plain.weights);
        assert_eq!(built.goals.len(), 2);
    }

    #[test]
    fn the_same_labels_give_the_same_weights() {
        let labels = unsure(200);
        let task = task(SPEC.hidden, vec![misses().at_most(0.06)]);
        assert_eq!(build(&task, &labels), build(&task, &labels));
    }

    #[test]
    fn what_cannot_be_reached_is_refused() {
        let labels = unsure(300);
        let both = vec![misses().at_most(0.001), false_alarms().at_most(0.001)];
        let Err(BuildError::NotReady(shortcomings)) = build(&task(SPEC.hidden, both), &labels)
        else {
            panic!("nobody can do that");
        };
        assert!(!shortcomings.unmet_goals.is_empty());
        let small = vec![bytes().at_most(50.0)];
        let refused = build(&task(Hidden::Grown, small), &labels).unwrap_err();
        assert!(refused.to_string().contains("at most 50"), "{refused}");
    }

    #[test]
    fn a_limit_that_nobody_can_be_sure_of_is_refused() {
        let labels = unsure(400);
        let build = |goal| build(&task(SPEC.hidden, vec![goal]), &labels);
        let refused = build(misses().at_most(0.01)).unwrap_err().to_string();
        assert!(
            refused.contains("it takes at least 299 labels"),
            "{refused}"
        );
        // It doesn't make the network say yes to everything, or cases would fail that have nothing to do
        // with it.
        assert!(refused.contains("0 of 2 eval cases fail"), "{refused}");

        let built = build(misses().at_most(0.01).on_average()).unwrap();
        assert!(built.goals[0].is_met() && built.goals[0].at_worst().is_none());
    }

    /// 5% of all sets of labels may be so unlucky that it goes wrong, which makes two of 40.
    #[test]
    fn a_limit_also_holds_for_inputs_without_a_label() {
        const LIMIT: f32 = 0.08;
        let fresh: Vec<_> = unsure_as(20_000, 999)
            .samples()
            .filter(|sample| sample.target[0] > 0.5)
            .map(|sample| sample.encode(&SPEC).unwrap())
            .collect();
        let broken = |goal: fn() -> Goal<bool>| {
            let task = task(SPEC.hidden, vec![goal()]);
            let sets = (0..40).filter(|&seed| {
                let built = build(&task, &unsure_as(500, seed)).unwrap();
                let missed = |sample: &&EncodedSample| logits(&built.weights, sample)[0] <= 0.0;
                let missed = fresh.iter().filter(missed).count();
                missed as f32 > LIMIT * fresh.len() as f32
            });
            sets.count()
        };
        let sure = broken(|| misses().at_most(LIMIT));
        let on_average = broken(|| misses().at_most(LIMIT).on_average());
        assert!(sure <= 2 && on_average > sure, "{sure} and {on_average}");
    }

    /// How often networks learn, for five exams.
    fn lessons(goal: Goal<bool>) -> usize {
        let labels = unsure(300);
        let task = task(SPEC.hidden, vec![goal]);
        let raw: Vec<_> = labels.samples().cloned().collect();
        let encoded: Vec<_> = raw.iter().map(|one| one.encode(&SPEC).unwrap()).collect();
        let exams = (0..5).map(|fold| (0..raw.len()).filter(|i| i % 5 == fold).collect());
        let balancer = Balancer::new(&task, &raw, &encoded, &[], exams.collect());
        let mut lessons = 0;
        let trainer = SimpleMlpTrainer::default();
        balancer
            .balance(None, &mut |_, samples, _| {
                lessons += 1;
                let mut rng = Rng::seeded(1);
                let weights = trainer.initialize(&SPEC, &mut rng);
                let mut session = TrainingSession::new(weights, rng);
                trainer.practise(&mut session, samples, 400)?;
                Ok(session.weights)
            })
            .unwrap();
        lessons
    }

    #[test]
    fn nobody_learns_again_if_it_is_enough_to_move_the_line() {
        assert_eq!(lessons(misses().at_most(0.06)), 5);
        assert_eq!(lessons((misses() * 10.0 + false_alarms()).minimize()), 5);
        // What a miss costs depends on the input.
        assert_eq!(lessons(misses().weighted_by("load").at_most(0.05)), 25);
    }

    #[test]
    fn the_line_is_where_as_many_are_above_it() {
        let line = |logits: &[f32], count| line(logits.iter().copied(), count);
        let logits = [3.0, -1.0, 0.5, -2.0, 1.0];
        assert_eq!(line(&logits, 3), 0.0);
        assert_eq!(line(&logits, 2), 0.75);
        assert_eq!(line(&logits, 4), -1.5);
        assert_eq!(line(&logits, 1), 2.0);
        // Three that are the same are on the same side, whatever is asked for.
        assert_eq!(line(&[2.0, 1.0, 1.0, 1.0, -1.0], 2), 1.5);
        assert_eq!(line(&[2.0, 1.0, 1.0, 1.0, -1.0], 3), 0.0);
        assert_eq!(line(&[1.0, 1.0], 1), 0.0);
        assert_eq!(line(&[], 0), 0.0);
        // Everybody or nobody.
        assert!(line(&[3.0, 2.0, 1.0], 0) > 3.0);
        assert!(line(&[-3.0, -2.0, -1.0], 3) < -3.0);
        assert_eq!(line(&[-3.0, -2.0], 0), 0.0);
        assert_eq!(line(&[3.0, 2.0], 2), 0.0);
        // There is no number between these two.
        let next = f32::from_bits(1.0_f32.to_bits() + 1);
        assert!(line(&[next, 1.0], 1) == 1.0);
    }

    #[test]
    fn it_does_not_matter_whether_a_sum_is_one_goal_or_two() {
        let labels = unsure(300);
        let raw: Vec<_> = labels.samples().cloned().collect();
        let encoded: Vec<_> = raw.iter().map(|one| one.encode(&SPEC).unwrap()).collect();
        let everything = vec![(0..raw.len()).collect::<Vec<_>>()];
        let weights = build(&task(SPEC.hidden, vec![]), &labels).unwrap().weights;
        let stakes = |goals: Vec<Goal<bool>>| {
            let task = task(SPEC.hidden, goals);
            let balancer = Balancer::new(&task, &raw, &encoded, &[], everything.clone());
            let answers = balancer.sit_exams(std::slice::from_ref(&weights));
            let (_, totals) = balancer.measure(&answers, &Stakes::new(), size_of(&weights));
            balancer.stakes(&vec![1.0; task.goals().len()], &totals)
        };
        let one = stakes(vec![(misses() * 10.0 + false_alarms()).minimize()]);
        let two = stakes(vec![
            (misses() * 10.0).minimize(),
            false_alarms().minimize(),
        ]);
        assert!(one == two, "{:?} and {:?}", one[0], two[0]);
        // A miss is worth ten false alarms.
        assert!(one[0][0].lean > 1.5, "{:?}", one[0]);
    }

    /// Big machines matter more, and only for them it is worth asking twice.
    #[test]
    fn inputs_can_say_how_much_they_matter() {
        const INPUTS: &[Feature] = &[Feature::range("load", 0.0, 10.0), Feature::flag("big")];
        let spec = FunctionSpec {
            inputs: INPUTS,
            ..SPEC
        };
        let mut rng = Rng::seeded(3);
        let mut labels = LabelSet::default();
        for input in InputSampler::seeded(8).random(&spec, 600) {
            let overloaded = input[0] + rng.between(-1.0, 1.0) > 6.0;
            labels.insert(RawSample::new(input, [f32::from(u8::from(overloaded))]));
        }
        let trouble = |machine: FeatureRow<'_>, right: bool, answer: bool| match (right, answer) {
            (true, false) if machine.flag("big") => 20.0,
            (true, false) | (false, true) => 1.0,
            _ => 0.0,
        };
        let case = RawCase {
            input: vec![9.5, 1.0],
            expected: vec![1.0],
        };
        let task = Task::new(spec, [case], []).unwrap();
        let task = task.with_goals([mean(trouble).minimize().named("trouble")]);
        let built = build(&task.unwrap(), &labels).unwrap();
        let border = |big: f32| {
            let yes = |load: &f32| {
                let sample = RawSample::new([*load, big], [0.0]).encode(&spec).unwrap();
                logits(&built.weights, &sample)[0] > 0.0
            };
            let loads = (0..=1000).map(|i| i as f32 / 100.0);
            loads.into_iter().find(yes).unwrap_or(10.0)
        };
        let (big, small) = (border(1.0), border(0.0));
        assert!(big < 5.6 && (5.6..6.5).contains(&small), "{big} {small}");
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Size {
        Small,
        Medium,
        Large,
    }

    const SIZES: [Size; 3] = [Size::Small, Size::Medium, Size::Large];

    impl FeatureEncode for Size {
        const FEATURES: &'static [Feature] = &[
            Feature::flag("small"),
            Feature::flag("medium"),
            Feature::flag("large"),
        ];

        fn write(&self, out: &mut [f32]) {
            for (slot, size) in out.iter_mut().zip(SIZES) {
                *slot = f32::from(u8::from(*self == size));
            }
        }
    }

    impl FeatureDecode for Size {
        const ACTIVATION: Activation = Activation::Sigmoid;

        fn read(out: &[f32]) -> Self {
            let best = (0..3).max_by(|&a, &b| out[a].total_cmp(&out[b]));
            SIZES[best.unwrap()]
        }
    }

    #[test]
    fn one_of_several_options_can_be_the_careful_one() {
        let spec = FunctionSpec {
            outputs: Size::FEATURES,
            ..SPEC
        };
        let mut rng = Rng::seeded(4);
        let mut labels = LabelSet::default();
        for input in InputSampler::seeded(9).random(&spec, 500) {
            let load = input[0] + rng.between(-1.5, 1.5);
            let size = SIZES[usize::from(load > 3.0) + usize::from(load > 7.0)];
            let mut target = [0.0; 3];
            size.write(&mut target);
            labels.insert(RawSample::new(input, target));
        }
        let case = RawCase {
            input: vec![9.9, 0.0],
            expected: vec![0.0, 0.0, 1.0],
        };
        let too_small = || {
            share(|_, _, answer: Size| answer != Size::Large)
                .among(|_, right, _| right == Size::Large)
        };
        let measured = |goals: Vec<RawGoal>| {
            let task = Task::new(spec, [case.clone()], []).unwrap();
            let built = build(&task.with_goals(goals).unwrap(), &labels).unwrap();
            let samples: Vec<_> = labels.samples().collect();
            let task = Task::new(spec, [case.clone()], []).unwrap();
            let goal = too_small().minimize().named("too_small");
            standing(&task.with_goals([goal]).unwrap(), &built.weights, samples).1
        };
        let usual = measured(vec![]);
        let careful = measured(vec![too_small().at_most(0.02).named("too_small")]);
        assert!(usual > 0.05 && careful <= 0.02, "{usual} {careful}");
    }

    #[test]
    fn numbers_have_limits_too() {
        const NUMBER: &[Feature] = &[Feature::range("value", 0.0, 100.0)];
        let spec = FunctionSpec {
            outputs: NUMBER,
            activation: Activation::Identity,
            ..SPEC
        };
        let mut labels = LabelSet::default();
        for input in InputSampler::seeded(9).random(&spec, 200) {
            let value = 10.0 * input[0] * (1.0 - 0.5 * input[1]);
            labels.insert(RawSample::new(input, [value]));
        }
        let case = RawCase {
            input: vec![5.0, 0.0],
            expected: vec![50.0],
        };
        let build = |limit: f32| {
            let goal = error().at_most(limit).named("error");
            let task = Task::new(spec, [case.clone()], []).unwrap();
            build(&task.with_goals([goal]).unwrap(), &labels)
        };
        let built = build(5.0).unwrap();
        assert!(built.goals[0].value < 5.0 && built.mistakes.is_none());
        let refused = build(1e-6).unwrap_err().to_string();
        assert!(refused.contains("at most 0.000001"), "{refused}");
    }
}
