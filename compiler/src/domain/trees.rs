use nemalite::domain::Activation;
use nemalite::inference::{ln, sigmoid};

use super::{EncodedSample, Rng, Stake, sample_loss};

/// Most groups that the values of an input are sorted into. A tree only splits between groups. With fewer
/// of them, it couldn't tell two hospitals apart that stand next to each other in a list of a hundred.
const BINS: usize = 256;
/// Most trees, and how many in a row may bring nothing before the last one was the best.
const ROUNDS: usize = 600;
const PATIENCE: usize = 40;

/// How trees learn. No single way is the best one for all samples, so there are several.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Manner {
    /// Yes-or-no questions from the root of a tree to an answer.
    depth: usize,
    /// How much of what is still wrong each tree puts right.
    rate: f32,
    /// Each tree sees this share of the samples and of the inputs. So they don't all make the same mistake.
    samples_seen: f32,
    inputs_seen: f32,
    /// Evidence that both sides of a split need.
    least_evidence: f32,
}

impl Manner {
    pub const ALL: [Self; 3] = [
        // Careful, and usually the best one.
        Self {
            depth: 6,
            rate: 0.08,
            samples_seen: 0.8,
            inputs_seen: 0.6,
            least_evidence: 1.0,
        },
        // Learns by heart. That's right if something follows from who it is, such as the number of a class.
        Self {
            depth: 8,
            rate: 0.15,
            samples_seen: 1.0,
            inputs_seen: 1.0,
            least_evidence: 0.3,
        },
        // Never looks at more than two inputs at once, and so it doesn't see what isn't there.
        Self {
            depth: 2,
            rate: 0.1,
            samples_seen: 0.8,
            inputs_seen: 1.0,
            least_evidence: 1.0,
        },
    ];
}

/// An answer counts as if this much evidence for "no change" came on top.
const DOUBT: f32 = 1.0;
/// A split has to bring more than rounding.
const LEAST_GAIN: f32 = 1e-6;

/// Many small decision trees, each of which puts right what those before it got wrong (Friedman, "Greedy
/// function approximation: a gradient boosting machine", 2001; the second derivatives are from Chen and
/// Guestrin, "XGBoost", 2016).
///
/// They never ship. They see steps and thresholds that a small network takes long to find on its own, and
/// networks can learn from them.
///
/// Every tree has an answer for all outputs, so that ten classes take little longer than two.
#[derive(Clone, Debug, PartialEq)]
pub struct Trees {
    /// Logits before the first tree.
    start: Vec<f32>,
    trees: Vec<Tree>,
}

/// What all cuts of some trees were good for, for each limit of each input. See [`Orchard::weigh`].
#[derive(Clone, Debug, Default)]
pub struct Gains(Vec<Vec<f32>>);

/// Two values of an input that are next to each other and belong on different sides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    pub input: usize,
    pub from: f32,
    pub to: f32,
}

#[derive(Clone, Debug, PartialEq)]
struct Tree {
    /// The first one is the root.
    nodes: Vec<Node>,
    /// What to add to each logit, for all leaves one after the other.
    answers: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Node {
    /// Go on at `next` if the input is at most `limit`, and one further otherwise.
    Split {
        input: usize,
        limit: f32,
        next: usize,
        /// How much better the answers got by it.
        gain: f32,
    },
    /// Where its answers begin.
    Leaf(usize),
}

impl Trees {
    /// What they say about an input, before the activation.
    pub fn logits(&self, input: &[f32]) -> Vec<f32> {
        let mut logits = self.start.clone();
        for tree in &self.trees {
            tree.add_to(&mut logits, input);
        }
        logits
    }
}

impl Tree {
    fn add_to(&self, logits: &mut [f32], input: &[f32]) {
        let mut at = 0;
        loop {
            match self.nodes[at] {
                Node::Split {
                    input: slot,
                    limit,
                    next,
                    ..
                } => at = next + usize::from(input[slot] > limit),
                Node::Leaf(from) => {
                    for (logit, answer) in logits.iter_mut().zip(&self.answers[from..]) {
                        *logit += answer;
                    }
                    return;
                }
            }
        }
    }
}

/// Samples whose inputs are sorted into groups. That takes a while, so all trees share it.
#[derive(Debug)]
pub struct Orchard<'a> {
    activation: Activation,
    samples: &'a [EncodedSample],
    outputs: usize,
    /// For each input, the limits between its groups.
    limits: Vec<Vec<f32>>,
    /// For each input, the group of every sample.
    bins: Vec<Vec<u8>>,
}

/// For each bin, the first derivatives of all outputs and then the second ones.
type Histogram = Vec<f32>;

/// A node that isn't finished yet.
struct Open {
    node: usize,
    depth: usize,
    rows: Vec<u32>,
    histogram: Histogram,
}

struct Split {
    gain: f32,
    /// Position among the inputs that this tree sees.
    slot: usize,
    bin: usize,
}

impl<'a> Orchard<'a> {
    pub fn new(activation: Activation, samples: &'a [EncodedSample]) -> Self {
        let inputs = samples.first().map_or(0, |one| one.input.len());
        let limits: Vec<_> = (0..inputs).map(|slot| limits(samples, slot)).collect();
        let bin = |slot: usize, sample: &EncodedSample| {
            limits[slot].partition_point(|limit| *limit < sample.input[slot]) as u8
        };
        let bins = (0..inputs).map(|slot| samples.iter().map(|one| bin(slot, one)).collect());
        Self {
            activation,
            samples,
            outputs: samples.first().map_or(0, |one| one.target.len()),
            bins: bins.collect(),
            limits,
        }
    }

    /// Grows trees on some samples for as long as they get better on others.
    pub fn grow(&self, manner: Manner, lessons: &[usize], exam: &[usize], rng: &mut Rng) -> Trees {
        let start = self.start(lessons);
        let mut logits: Vec<_> = self.samples.iter().map(|_| start.clone()).collect();
        let mut trees = Trees {
            start,
            trees: Vec::new(),
        };
        let mut slots: Vec<_> = (0..self.limits.len())
            .filter(|&slot| !self.limits[slot].is_empty())
            .collect();
        if slots.is_empty() || lessons.is_empty() {
            return trees;
        }
        let seen = ((slots.len() as f32 * manner.inputs_seen) as usize + 1).min(slots.len());
        let mut slopes = vec![0.0; 2 * self.outputs * self.samples.len()];
        let mut best = (f32::INFINITY, 0);
        for round in 1..=ROUNDS {
            for &row in lessons {
                let slopes = &mut slopes[2 * self.outputs * row..][..2 * self.outputs];
                self.slopes(&self.samples[row], &logits[row], slopes);
            }
            rng.shuffle(&mut slots);
            let rows = lessons.iter().filter(|_| rng.unit() < manner.samples_seen);
            let tree = self.tree(
                manner,
                rows.map(|&row| row as u32).collect(),
                &slots[..seen],
                &slopes,
            );
            for &row in lessons.iter().chain(exam) {
                tree.add_to(&mut logits[row], &self.samples[row].input);
            }
            trees.trees.push(tree);
            let losses = exam.iter().map(|&row| {
                let sample = &self.samples[row];
                sample_loss(self.activation, &logits[row], sample)
            });
            let loss = losses.sum::<f32>();
            if loss < best.0 {
                best = (loss, round);
            } else if round - best.1 >= PATIENCE {
                break;
            }
        }
        trees.trees.truncate(best.1);
        trees
    }

    /// How much better all answers got by each cut of these trees, on top of what is known already.
    pub fn weigh(&self, trees: &Trees, gains: &mut Gains) {
        let limits = self.limits.iter().map(|limits| vec![0.0; limits.len()]);
        if gains.0.is_empty() {
            gains.0 = limits.collect();
        }
        for node in trees.trees.iter().flat_map(|tree| &tree.nodes) {
            if let Node::Split {
                input, limit, gain, ..
            } = *node
            {
                let at = self.limits[input].partition_point(|one| *one < limit);
                gains.0[input][at] += gain;
            }
        }
    }

    /// Where trees have cut, with those cuts first that made the largest difference.
    pub fn cuts(&self, gains: &Gains) -> Vec<Cut> {
        let mut cuts = Vec::new();
        for (input, gains) in gains.0.iter().enumerate() {
            let mut values: Vec<_> = self.samples.iter().map(|one| one.input[input]).collect();
            values.sort_by(f32::total_cmp);
            let limits = self.limits[input].iter().zip(gains);
            cuts.extend(
                limits
                    .filter(|one| *one.1 > 0.0)
                    .filter_map(|(&limit, &gain)| {
                        let above = values.partition_point(|value| *value <= limit);
                        // Between two values that are as close as can be, a limit is one of them.
                        let (from, to) = (*values.get(above.checked_sub(1)?)?, *values.get(above)?);
                        Some((gain, Cut { input, from, to }))
                    }),
            );
        }
        cuts.sort_by(|a, b| b.0.total_cmp(&a.0));
        cuts.into_iter().map(|one| one.1).collect()
    }

    /// The best answer that is the same for every input.
    fn start(&self, lessons: &[usize]) -> Vec<f32> {
        let mean = |output: usize| {
            let (mut sum, mut all) = (0.0, 0.0);
            for sample in lessons.iter().map(|&row| &self.samples[row]) {
                let weight = sample.stakes.get(output).map_or(1.0, |stake| stake.weight);
                sum += weight * sample.target[output];
                all += weight;
            }
            if all > 0.0 { sum / all } else { 0.0 }
        };
        (0..self.outputs)
            .map(|output| match self.activation {
                Activation::Identity => mean(output),
                Activation::Sigmoid => {
                    let share = mean(output).clamp(0.001, 0.999);
                    ln(share / (1.0 - share))
                }
            })
            .collect()
    }

    /// How fast the loss of each output changes with its logit, and how fast that changes.
    fn slopes(&self, sample: &EncodedSample, logits: &[f32], slopes: &mut [f32]) {
        let (first, second) = slopes.split_at_mut(self.outputs);
        for (output, (&logit, &target)) in logits.iter().zip(&sample.target).enumerate() {
            let stake = sample.stakes.get(output);
            let Stake { weight, lean } = stake.copied().unwrap_or(Stake {
                weight: 1.0,
                lean: 0.0,
            });
            (first[output], second[output]) = match self.activation {
                Activation::Identity => (weight * (logit - lean - target), weight),
                Activation::Sigmoid => {
                    let chance = sigmoid(logit - lean);
                    (
                        weight * (chance - target),
                        weight * (chance * (1.0 - chance)).max(1e-6),
                    )
                }
            };
        }
    }

    fn tree(&self, manner: Manner, rows: Vec<u32>, slots: &[usize], slopes: &[f32]) -> Tree {
        let mut tree = Tree {
            nodes: vec![Node::Leaf(0)],
            answers: Vec::new(),
        };
        let histogram = self.histogram(&rows, slots, slopes);
        let mut open = vec![Open {
            node: 0,
            depth: 0,
            rows,
            histogram,
        }];
        while let Some(here) = open.pop() {
            let total = self.total(&here.rows, slopes);
            let split = (here.depth < manner.depth && here.rows.len() > 1)
                .then(|| self.best_split(manner, &here.histogram, slots, &total))
                .flatten();
            let Some(split) = split else {
                tree.nodes[here.node] = Node::Leaf(tree.answers.len());
                let (first, second) = total.split_at(self.outputs);
                let answers = first.iter().zip(second);
                (tree.answers).extend(answers.map(|(g, h)| -manner.rate * g / (h + DOUBT)));
                continue;
            };
            let input = slots[split.slot];
            let bins = &self.bins[input];
            let (left, right): (Vec<_>, Vec<_>) = (here.rows.iter().copied())
                .partition(|&row| usize::from(bins[row as usize]) <= split.bin);
            let next = tree.nodes.len();
            tree.nodes[here.node] = Node::Split {
                input,
                limit: self.limits[input][split.bin],
                next,
                gain: split.gain,
            };
            tree.nodes.extend([Node::Leaf(0); 2]);
            let depth = here.depth + 1;
            let (first, second) = if depth == manner.depth {
                (Vec::new(), Vec::new())
            } else if left.len() < right.len() {
                let first = self.histogram(&left, slots, slopes);
                let second = without(here.histogram, &first);
                (first, second)
            } else {
                let second = self.histogram(&right, slots, slopes);
                (without(here.histogram, &second), second)
            };
            for (node, rows, histogram) in [(next, left, first), (next + 1, right, second)] {
                open.push(Open {
                    node,
                    depth,
                    rows,
                    histogram,
                });
            }
        }
        tree
    }

    fn total(&self, rows: &[u32], slopes: &[f32]) -> Vec<f32> {
        let width = 2 * self.outputs;
        let mut total = vec![0.0; width];
        for &row in rows {
            add(&mut total, &slopes[width * row as usize..][..width]);
        }
        total
    }

    /// The slopes of these samples, summed up for each group of each input.
    fn histogram(&self, rows: &[u32], slots: &[usize], slopes: &[f32]) -> Histogram {
        match self.outputs {
            1 => self.histogram_of::<2>(rows, slots, slopes),
            _ => {
                let width = 2 * self.outputs;
                let mut histogram = vec![0.0; width * BINS * slots.len()];
                for (&slot, part) in slots.iter().zip(histogram.chunks_exact_mut(width * BINS)) {
                    for &row in rows {
                        let row = row as usize;
                        let bin = width * usize::from(self.bins[slot][row]);
                        add(&mut part[bin..][..width], &slopes[width * row..][..width]);
                    }
                }
                histogram
            }
        }
    }

    /// The same if the number of outputs is known, which is a lot faster.
    fn histogram_of<const WIDTH: usize>(
        &self,
        rows: &[u32],
        slots: &[usize],
        slopes: &[f32],
    ) -> Histogram {
        let (slopes, _) = slopes.as_chunks::<WIDTH>();
        let own: Vec<_> = rows.iter().map(|&row| slopes[row as usize]).collect();
        let mut histogram = vec![[0.0; WIDTH]; BINS * slots.len()];
        let (parts, _) = histogram.as_chunks_mut::<BINS>();
        for (&slot, part) in slots.iter().zip(parts) {
            let bins = &self.bins[slot];
            for (&row, slopes) in rows.iter().zip(&own) {
                add(&mut part[usize::from(bins[row as usize]) % BINS], slopes);
            }
        }
        histogram.into_flattened()
    }

    fn best_split(
        &self,
        manner: Manner,
        histogram: &[f32],
        slots: &[usize],
        total: &[f32],
    ) -> Option<Split> {
        let width = 2 * self.outputs;
        let before = worth(total);
        let all: f32 = total[self.outputs..].iter().sum();
        let mut best: Option<Split> = None;
        let mut left = vec![0.0; width];
        for (slot, part) in histogram.chunks_exact(width * BINS).enumerate() {
            left.fill(0.0);
            let limits = &self.limits[slots[slot]];
            for (bin, slopes) in part.chunks_exact(width).take(limits.len()).enumerate() {
                if slopes[width - 1] <= LEAST_GAIN {
                    // Nobody is in this group.
                    continue;
                }
                add(&mut left, slopes);
                let evidence: f32 = left[self.outputs..].iter().sum();
                if evidence < manner.least_evidence {
                    continue;
                }
                if all - evidence < manner.least_evidence {
                    break;
                }
                let gain = worth(&left) + worth_of_rest(total, &left) - before;
                if gain > best.as_ref().map_or(LEAST_GAIN, |best| best.gain) {
                    best = Some(Split { gain, slot, bin });
                }
            }
        }
        best
    }
}

/// How much the best answer for some samples takes away from their loss.
fn worth(slopes: &[f32]) -> f32 {
    let (first, second) = slopes.split_at(slopes.len() / 2);
    let parts = first.iter().zip(second).map(|(g, h)| g * g / (h + DOUBT));
    parts.sum()
}

fn worth_of_rest(total: &[f32], part: &[f32]) -> f32 {
    let half = total.len() / 2;
    let rest = |i: usize| total[i] - part[i];
    let parts = (0..half).map(|i| rest(i) * rest(i) / (rest(half + i) + DOUBT));
    parts.sum()
}

#[inline(always)]
fn add(sum: &mut [f32], values: &[f32]) {
    for (sum, value) in sum.iter_mut().zip(values) {
        *sum += value;
    }
}

/// What is left of a histogram without some of its samples. Faster than counting the rest.
fn without(mut histogram: Histogram, part: &[f32]) -> Histogram {
    for (all, part) in histogram.iter_mut().zip(part) {
        *all -= part;
    }
    histogram
}

/// Limits between groups of about the same size, or between all values if there are few of them.
fn limits(samples: &[EncodedSample], slot: usize) -> Vec<f32> {
    let mut values: Vec<_> = samples.iter().map(|one| one.input[slot]).collect();
    values.sort_by(f32::total_cmp);
    let steps = values.windows(2).filter(|pair| pair[0] < pair[1]).count();
    let mut limits = Vec::new();
    let (mut left, mut held) = (values.len(), 0);
    for pair in values.windows(2) {
        held += 1;
        // A value that comes up often fills a group by itself, and the others share what is left.
        let is_full = steps < BINS || held * (BINS - limits.len()) >= left;
        if pair[0] < pair[1] && is_full && limits.len() < BINS - 1 {
            limits.push(f32::midpoint(pair[0], pair[1]));
            left -= held;
            held = 0;
        }
    }
    limits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(input: impl Into<Vec<f32>>, target: impl Into<Vec<f32>>) -> EncodedSample {
        EncodedSample {
            input: input.into(),
            target: target.into(),
            stakes: Vec::new(),
            origin: 0,
        }
    }

    /// Points in a square, and what a rule says about them.
    fn square(count: usize, seed: u64, rule: fn(f32, f32) -> Vec<f32>) -> Vec<EncodedSample> {
        let mut rng = Rng::seeded(seed);
        (0..count)
            .map(|_| {
                let (x, y) = (rng.between(-1.0, 1.0), rng.between(-1.0, 1.0));
                sample([x, y, 0.5], rule(x, y))
            })
            .collect()
    }

    /// Grows trees on three of four samples, and returns them with how far they are off on new ones.
    fn learn(activation: Activation, rule: fn(f32, f32) -> Vec<f32>) -> (Trees, f32) {
        let samples = square(1_200, 1, rule);
        let (exam, lessons): (Vec<usize>, Vec<_>) =
            (0..samples.len()).partition(|row| row % 4 == 0);
        let trees = Orchard::new(activation, &samples).grow(
            Manner::ALL[0],
            &lessons,
            &exam,
            &mut Rng::seeded(2),
        );
        let others = square(1_000, 3, rule);
        let losses = others
            .iter()
            .map(|one| sample_loss(activation, &trees.logits(&one.input), one));
        let loss = losses.sum::<f32>() / others.len() as f32;
        (trees, loss)
    }

    #[test]
    fn they_see_steps_that_have_nothing_to_do_with_each_other() {
        let corners = |x: f32, y: f32| vec![f32::from(u8::from((x > 0.2) != (y > -0.4)))];
        let (trees, loss) = learn(Activation::Sigmoid, corners);
        assert!(loss < 0.06, "{loss}");
        assert!(!trees.trees.is_empty() && trees.trees.len() <= ROUNDS);
    }

    #[test]
    fn one_tree_answers_for_all_outputs() {
        let thirds = |x: f32, _: f32| {
            let which = if x < -0.3 {
                0
            } else {
                1 + usize::from(x > 0.4)
            };
            (0..3)
                .map(|one| f32::from(u8::from(one == which)))
                .collect()
        };
        let (_, loss) = learn(Activation::Sigmoid, thirds);
        assert!(loss < 0.03, "{loss}");
        let numbers = |x: f32, y: f32| vec![x * x, 3.0 * y];
        let (_, loss) = learn(Activation::Identity, numbers);
        assert!(loss < 0.01, "{loss}");
    }

    #[test]
    fn they_stop_before_they_learn_noise_by_heart() {
        let mut samples = square(400, 4, |_, _| vec![0.0]);
        let mut rng = Rng::seeded(5);
        samples
            .iter_mut()
            .for_each(|one| one.target[0] = f32::from(u8::from(rng.unit() < 0.5)));
        let (exam, lessons): (Vec<usize>, Vec<_>) = (0..400).partition(|row| row % 4 == 0);
        let trees = Orchard::new(Activation::Sigmoid, &samples).grow(
            Manner::ALL[0],
            &lessons,
            &exam,
            &mut rng,
        );
        assert!(trees.trees.len() < 20, "{}", trees.trees.len());
    }

    #[test]
    fn an_expensive_sample_counts_for_more() {
        let mut samples: Vec<_> = (0..200)
            .map(|row| {
                sample(
                    [f32::from(u8::from(row % 2 == 0))],
                    [f32::from(u8::from(row % 4 < 2))],
                )
            })
            .collect();
        let even = Orchard::new(Activation::Sigmoid, &samples)
            .grow(
                Manner::ALL[0],
                &(0..200).collect::<Vec<_>>(),
                &(0..200).collect::<Vec<_>>(),
                &mut Rng::seeded(1),
            )
            .logits(&[1.0])[0];
        assert!(even.abs() < 0.3, "{even}");
        for (row, one) in samples.iter_mut().enumerate() {
            let weight = if row % 4 < 2 { 9.0 } else { 1.0 };
            one.stakes = vec![Stake { weight, lean: 0.0 }];
        }
        let all: Vec<_> = (0..200).collect();
        let trees = Orchard::new(Activation::Sigmoid, &samples).grow(
            Manner::ALL[0],
            &all,
            &all,
            &mut Rng::seeded(1),
        );
        // Nine to one.
        let logit = trees.logits(&[1.0])[0];
        assert!((logit - ln(9.0)).abs() < 0.3, "{logit}");
    }

    #[test]
    fn groups_are_cut_where_values_differ_and_never_run_out() {
        // One value makes up half of the samples, and the others are all different.
        let samples: Vec<_> = (0..2_000)
            .map(|row| sample([if row % 2 == 0 { 0.0 } else { row as f32 }], [0.0]))
            .collect();
        let limits = limits(&samples, 0);
        assert!((40..BINS).contains(&limits.len()), "{}", limits.len());
        assert!(
            limits.is_sorted() && limits[0] > 0.0 && limits[0] < 40.0,
            "{limits:?}"
        );
        // As few values as there are groups: every step gets a limit.
        let samples: Vec<_> = (0..500)
            .map(|row| sample([(row % 60) as f32], [0.0]))
            .collect();
        assert_eq!(super::limits(&samples, 0).len(), 59);
        assert!(super::limits(&samples[..1], 0).is_empty());
    }

    /// Eighty classes in a school, and everybody in some of them has passed.
    fn classes() -> Vec<EncodedSample> {
        let has_passed = |class: usize| class * 7 % 11 < 4;
        (0..800)
            .map(|row| {
                let class = row * 13 % 80;
                let passed = f32::from(u8::from(has_passed(class)));
                sample([class as f32, (row % 7) as f32], [passed])
            })
            .collect()
    }

    #[test]
    fn some_learn_by_heart_what_has_no_reason() {
        let samples = classes();
        // Each class has ten rows, and one of them is in the exam.
        let (exam, lessons): (Vec<usize>, Vec<_>) = (0..800).partition(|row| row / 80 == row % 10);
        let orchard = Orchard::new(Activation::Sigmoid, &samples);
        let losses = Manner::ALL.map(|manner| {
            let trees = orchard.grow(manner, &lessons, &exam, &mut Rng::seeded(1));
            let losses = exam.iter().map(|&row| {
                let logits = trees.logits(&samples[row].input);
                sample_loss(Activation::Sigmoid, &logits, &samples[row])
            });
            losses.sum::<f32>() / exam.len() as f32
        });
        assert!(losses[1] < 0.02 && losses[1] < losses[2], "{losses:?}");
    }

    #[test]
    fn they_know_where_they_have_cut() {
        let samples = classes();
        let all: Vec<_> = (0..800).collect();
        let orchard = Orchard::new(Activation::Sigmoid, &samples);
        let trees = orchard.grow(Manner::ALL[1], &all, &all, &mut Rng::seeded(1));
        let mut gains = Gains::default();
        orchard.weigh(&trees, &mut gains);
        let cuts = orchard.cuts(&gains);
        // Two classes that are next to each other in the list belong on different sides of 51 cuts.
        let is_needed = |cut: &Cut| {
            let has_passed = |class: f32| class as usize * 7 % 11 < 4;
            cut.input == 0 && has_passed(cut.from) != has_passed(cut.to)
        };
        let needed = (0..79).filter(|&class| {
            let (from, to) = (class as f32, (class + 1) as f32);
            is_needed(&Cut { input: 0, from, to })
        });
        let needed = needed.count();
        let found = cuts[..needed].iter().filter(|cut| is_needed(cut)).count();
        assert!(10 * found >= 9 * needed, "{found} of {needed}");
        assert!(cuts.iter().all(|cut| cut.from < cut.to));
        // Trees that never cut have nothing to say.
        let stump = Orchard::new(Activation::Sigmoid, &samples[..1]);
        let trees = stump.grow(Manner::ALL[0], &[0], &[0], &mut Rng::seeded(1));
        let mut gains = Gains::default();
        stump.weigh(&trees, &mut gains);
        assert_eq!(stump.cuts(&gains), []);
    }

    #[test]
    fn nothing_to_go_by_gives_the_average() {
        let samples: Vec<_> = (0..40)
            .map(|row| sample([1.0], [f32::from(u8::from(row < 10))]))
            .collect();
        let all: Vec<_> = (0..40).collect();
        let trees = Orchard::new(Activation::Sigmoid, &samples).grow(
            Manner::ALL[0],
            &all,
            &all,
            &mut Rng::seeded(1),
        );
        assert!((sigmoid(trees.logits(&[1.0])[0]) - 0.25).abs() < 1e-4);
    }
}
