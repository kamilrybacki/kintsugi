use nemalite::domain::Activation;
use nemalite::inference::{ln, sigmoid};

use super::{EncodedSample, Rng, Stake, sample_loss};

/// Most groups that the values of an input are sorted into. A tree only splits between groups.
const BINS: usize = 64;
/// Yes-or-no questions from the root of a tree to an answer.
const DEPTH: usize = 6;
/// How much of what is still wrong each tree puts right.
const RATE: f32 = 0.08;
/// Most trees, and how many in a row may bring nothing before the last one was the best.
const ROUNDS: usize = 600;
const PATIENCE: usize = 40;
/// Each tree sees this share of the samples and of the inputs. So they don't all make the same mistake.
const SAMPLES_SEEN: f32 = 0.8;
const INPUTS_SEEN: f32 = 0.6;
/// An answer counts as if this much evidence for "no change" came on top.
const DOUBT: f32 = 1.0;
/// Evidence that both sides of a split need.
const LEAST_EVIDENCE: f32 = 1.0;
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
    pub fn grow(&self, lessons: &[usize], exam: &[usize], rng: &mut Rng) -> Trees {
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
        let seen = ((slots.len() as f32 * INPUTS_SEEN) as usize + 1).min(slots.len());
        let mut slopes = vec![0.0; 2 * self.outputs * self.samples.len()];
        let mut best = (f32::INFINITY, 0);
        for round in 1..=ROUNDS {
            for &row in lessons {
                let slopes = &mut slopes[2 * self.outputs * row..][..2 * self.outputs];
                self.slopes(&self.samples[row], &logits[row], slopes);
            }
            rng.shuffle(&mut slots);
            let rows = lessons.iter().filter(|_| rng.unit() < SAMPLES_SEEN);
            let tree = self.tree(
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

    fn tree(&self, rows: Vec<u32>, slots: &[usize], slopes: &[f32]) -> Tree {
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
            let split = (here.depth < DEPTH && here.rows.len() > 1)
                .then(|| self.best_split(&here.histogram, slots, &total))
                .flatten();
            let Some(split) = split else {
                tree.nodes[here.node] = Node::Leaf(tree.answers.len());
                let (first, second) = total.split_at(self.outputs);
                let answers = first.iter().zip(second);
                (tree.answers).extend(answers.map(|(g, h)| -RATE * g / (h + DOUBT)));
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
            };
            tree.nodes.extend([Node::Leaf(0); 2]);
            let depth = here.depth + 1;
            let (first, second) = if depth == DEPTH {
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

    fn best_split(&self, histogram: &[f32], slots: &[usize], total: &[f32]) -> Option<Split> {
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
                if evidence < LEAST_EVIDENCE {
                    continue;
                }
                if all - evidence < LEAST_EVIDENCE {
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
        let trees = Orchard::new(activation, &samples).grow(&lessons, &exam, &mut Rng::seeded(2));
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
        let trees = Orchard::new(Activation::Sigmoid, &samples).grow(&lessons, &exam, &mut rng);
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
        let trees =
            Orchard::new(Activation::Sigmoid, &samples).grow(&all, &all, &mut Rng::seeded(1));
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

    #[test]
    fn nothing_to_go_by_gives_the_average() {
        let samples: Vec<_> = (0..40)
            .map(|row| sample([1.0], [f32::from(u8::from(row < 10))]))
            .collect();
        let all: Vec<_> = (0..40).collect();
        let trees =
            Orchard::new(Activation::Sigmoid, &samples).grow(&all, &all, &mut Rng::seeded(1));
        assert!((sigmoid(trees.logits(&[1.0])[0]) - 0.25).abs() < 1e-4);
    }
}
