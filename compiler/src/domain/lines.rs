use nemalite::domain::Activation;
use nemalite::inference::{ln, sigmoid};

use super::EncodedSample;

/// How strongly the weights are held back, from a lot to hardly at all. Which of them is right depends on
/// how many samples there are and how noisy they are, so whoever uses them has to try.
pub const HOLDS: [f32; 5] = [300.0, 30.0, 3.0, 0.3, 0.03];
/// Most values of an input whose place is written down. The ones in between lie on a line.
const KNOTS: usize = 64;
/// The largest and the smallest values aren't further out than this share of all others.
const EDGE: f32 = 0.01;
/// How often the curve of the loss is measured again for each strength, and how often all weights are put
/// right in between.
const ROUNDS: usize = 6;
const SWEEPS: usize = 6;
/// Changes of a logit that no answer would show.
const SETTLED: f32 = 1e-3;
/// A sample whose answer is almost certain still counts a little, or one step could go anywhere.
const LEAST_CURVE: f32 = 0.02;

/// Inputs with every number on the same scale: how many others are larger, and how many are smaller.
///
/// Many numbers are bunched up at one end, such as incomes, ages of companies or shares of sick people. On
/// their own scale, one outlier decides where a straight line goes. This is the logarithm of the odds that
/// another value is smaller, which makes most of them about as wide as they are high.
#[derive(Clone, Debug, PartialEq)]
pub struct Straightened {
    curves: Vec<Curve>,
}

/// Some values in ascending order, and where they are on the new scale.
#[derive(Clone, Debug, PartialEq)]
struct Curve {
    values: Vec<f32>,
    places: Vec<f32>,
}

impl Straightened {
    pub fn new(samples: &[EncodedSample]) -> Self {
        let inputs = samples.first().map_or(0, |one| one.input.len());
        let curves = (0..inputs)
            .map(|slot| Curve::new(samples.iter().map(|one| one.input[slot]).collect()))
            .collect();
        Self { curves }
    }

    pub fn apply(&self, input: &[f32]) -> Vec<f32> {
        let pairs = self.curves.iter().zip(input);
        pairs.map(|(curve, &value)| curve.place(value)).collect()
    }
}

impl Curve {
    fn new(mut values: Vec<f32>) -> Self {
        values.sort_by(f32::total_cmp);
        let count = values.len() as f32;
        // Each value with the share of samples below it, and half of those that are the same.
        let mut places: Vec<(f32, f32)> = Vec::new();
        let mut from = 0;
        while from < values.len() {
            let same = values[from..].partition_point(|value| *value <= values[from]);
            let share = (from as f32 + same as f32 / 2.0) / count;
            places.push((values[from], share));
            from += same;
        }
        if places.len() > 2 {
            for (_, share) in &mut places {
                let share_ = share.clamp(EDGE, 1.0 - EDGE);
                *share = ln(share_ / (1.0 - share_));
            }
        }
        // As far from zero as anything else, on average.
        let place = |value: f32| {
            let at = places.partition_point(|one| one.0 < value);
            places[at].1
        };
        let mean = values.iter().map(|&value| place(value)).sum::<f32>() / count;
        let squares = values.iter().map(|&value| {
            let off = place(value) - mean;
            off * off
        });
        let spread = (squares.sum::<f32>() / count).sqrt();
        // What never changes says nothing.
        let factor = if spread > 1e-4 { 1.0 / spread } else { 0.0 };
        let kept = places.len().min(KNOTS);
        let kept = (0..kept).map(|knot| places[knot * (places.len() - 1) / (kept - 1).max(1)]);
        let (values, places) = kept
            .map(|(value, place)| (value, (place - mean) * factor))
            .unzip();
        Self { values, places }
    }

    fn place(&self, value: f32) -> f32 {
        let next = self.values.partition_point(|one| *one < value);
        if next == 0 {
            return self.places[0];
        }
        if next == self.values.len() {
            return self.places[next - 1];
        }
        let (low, high) = (self.values[next - 1], self.values[next]);
        let share = (value - low) / (high - low);
        self.places[next - 1] + share * (self.places[next] - self.places[next - 1])
    }
}

/// One weight for each input and output: a logistic regression, or a linear one for numbers.
///
/// It's the simplest thing that learns, and with few samples often the best one, because there is little
/// that it could get wrong. It never ships, networks learn from it.
#[derive(Clone, Debug, PartialEq)]
pub struct Lines {
    /// For each output, the weights of all inputs and then what is added to them.
    weights: Vec<Vec<f32>>,
}

impl Lines {
    /// Learns from these samples, once for each of [`HOLDS`]. The inputs are [`Straightened`] already.
    pub fn draw(
        activation: Activation,
        inputs: &[Vec<f32>],
        samples: &[&EncodedSample],
    ) -> Vec<Self> {
        debug_assert_eq!(inputs.len(), samples.len());
        let slots = inputs.first().map_or(0, Vec::len);
        let outputs = samples.first().map_or(0, |one| one.target.len());
        // One input after the other is looked at, so those of one input stand together.
        let columns: Vec<Vec<f32>> = (0..slots)
            .map(|slot| inputs.iter().map(|input| input[slot]).collect())
            .collect();
        let mut lines = vec![Vec::with_capacity(outputs); HOLDS.len()];
        for output in 0..outputs {
            let facts: Vec<_> = (samples.iter())
                .map(|one| {
                    let weight = one.stakes.get(output).map_or(1.0, |stake| stake.weight);
                    (one.target[output], weight)
                })
                .collect();
            let mut line = Line::level(activation, &columns, &facts);
            // Each strength goes on where the one before it has stopped.
            for (lines, hold) in lines.iter_mut().zip(HOLDS) {
                line.learn(hold);
                let mut weights = line.weights.clone();
                weights.push(line.start);
                lines.push(weights);
            }
        }
        lines.into_iter().map(|weights| Self { weights }).collect()
    }

    /// What they say about an input, before the activation.
    pub fn logits(&self, straightened: &[f32]) -> Vec<f32> {
        (self.weights.iter())
            .map(|weights| {
                let (start, weights) = weights.split_last().expect("there is always a start");
                start + dot(weights, straightened)
            })
            .collect()
    }
}

/// The weights of one output while they are learned.
struct Line<'a> {
    activation: Activation,
    columns: &'a [Vec<f32>],
    /// What was right about each sample, and how much that counts.
    facts: &'a [(f32, f32)],
    start: f32,
    weights: Vec<f32>,
    logits: Vec<f32>,
}

impl<'a> Line<'a> {
    /// The best answer that is the same for every input.
    fn level(activation: Activation, columns: &'a [Vec<f32>], facts: &'a [(f32, f32)]) -> Self {
        let all = facts.iter().map(|fact| fact.1).sum::<f32>();
        let sum = facts.iter().map(|fact| fact.0 * fact.1).sum::<f32>();
        let mean = if all > 0.0 { sum / all } else { 0.0 };
        let start = match activation {
            Activation::Identity => mean,
            Activation::Sigmoid => {
                let share = mean.clamp(0.001, 0.999);
                ln(share / (1.0 - share))
            }
        };
        Self {
            activation,
            columns,
            facts,
            start,
            weights: vec![0.0; columns.len()],
            logits: vec![start; facts.len()],
        }
    }

    /// Newton's method, with one weight after the other instead of all at once (Friedman, Hastie and
    /// Tibshirani, "Regularization Paths for Generalized Linear Models via Coordinate Descent", 2010).
    fn learn(&mut self, hold: f32) {
        let mut before = self.loss(hold);
        for _ in 0..ROUNDS {
            let (start, weights, logits) = (self.start, self.weights.clone(), self.logits.clone());
            let most = self.step(hold);
            let mut loss = self.loss(hold);
            // Too far. Half of the way is always better than none, as long as the way was right.
            for _ in 0..4 {
                if loss <= before {
                    break;
                }
                let halve = |now: &mut [f32], then: &[f32]| {
                    for (now, then) in now.iter_mut().zip(then) {
                        *now = 0.5 * (*now + then);
                    }
                };
                self.start = 0.5 * (self.start + start);
                halve(&mut self.weights, &weights);
                halve(&mut self.logits, &logits);
                loss = self.loss(hold);
            }
            if loss > before {
                (self.start, self.weights, self.logits) = (start, weights, logits);
                return;
            }
            before = loss;
            if most < SETTLED {
                return;
            }
        }
    }

    /// One step of Newton's method. The largest change of a weight says how far it went.
    fn step(&mut self, hold: f32) -> f32 {
        // How fast the loss changes with each logit, and how fast that changes.
        let (mut slopes, curves): (Vec<_>, Vec<_>) = (self.logits.iter().zip(self.facts))
            .map(|(&logit, &(right, weight))| match self.activation {
                Activation::Identity => (weight * (right - logit), weight),
                Activation::Sigmoid => {
                    let said = sigmoid(logit);
                    let curve = (said * (1.0 - said)).max(LEAST_CURVE);
                    (weight * (right - said), weight * curve)
                }
            })
            .unzip();
        let all = curves.iter().sum::<f32>().max(f32::MIN_POSITIVE);
        let bends: Vec<_> = (self.columns.iter())
            .map(|column| dot_of_squares(column, &curves) + hold)
            .collect();
        let mut furthest = 0.0_f32;
        for _ in 0..SWEEPS {
            let mut most = 0.0_f32;
            let change = slopes.iter().sum::<f32>() / all;
            self.start += change;
            for ((slope, curve), logit) in slopes.iter_mut().zip(&curves).zip(&mut self.logits) {
                *slope -= change * curve;
                *logit += change;
            }
            for (slot, column) in self.columns.iter().enumerate() {
                let slope = dot(column, &slopes) - hold * self.weights[slot];
                let change = slope / bends[slot];
                if change.abs() < 0.01 * SETTLED {
                    continue;
                }
                self.weights[slot] += change;
                let parts = slopes.iter_mut().zip(&curves).zip(&mut self.logits);
                for (((slope, curve), logit), value) in parts.zip(column) {
                    let change = change * value;
                    *slope -= change * curve;
                    *logit += change;
                }
                most = most.max(change.abs());
            }
            furthest = furthest.max(most);
            if most < SETTLED {
                break;
            }
        }
        furthest
    }

    fn loss(&self, hold: f32) -> f32 {
        let losses = self.logits.iter().zip(self.facts);
        let losses = losses.map(|(&logit, &(right, weight))| {
            weight
                * match self.activation {
                    Activation::Identity => 0.5 * (logit - right) * (logit - right),
                    Activation::Sigmoid => {
                        // The other way round, a large logit would be too much for `exp`.
                        let unsure = -ln(sigmoid(logit.abs()));
                        let wrong = if logit > 0.0 { 1.0 - right } else { right };
                        unsure + wrong * logit.abs()
                    }
                }
        });
        losses.sum::<f32>() + 0.5 * hold * dot(&self.weights, &self.weights)
    }
}

/// Eight sums side by side, which a processor can do at once.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((a_parts, a_rest), (b_parts, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0.0; 8];
    for (a, b) in a_parts.iter().zip(b_parts) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    let rest = a_rest.iter().zip(b_rest).map(|(a, b)| a * b);
    sums.iter().sum::<f32>() + rest.sum::<f32>()
}

fn dot_of_squares(values: &[f32], factors: &[f32]) -> f32 {
    values
        .iter()
        .zip(factors)
        .map(|(value, factor)| value * value * factor)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{Rng, Stake, sample_loss};

    fn sample(input: &[f32], target: f32) -> EncodedSample {
        EncodedSample {
            input: input.to_vec(),
            target: vec![target],
            stakes: vec![],
            origin: 0,
        }
    }

    /// Weights for these samples, for each strength.
    fn draw(activation: Activation, samples: &[EncodedSample]) -> (Straightened, Vec<Lines>) {
        let straightened = Straightened::new(samples);
        let inputs: Vec<_> = samples
            .iter()
            .map(|one| straightened.apply(&one.input))
            .collect();
        let lines = Lines::draw(activation, &inputs, &samples.iter().collect::<Vec<_>>());
        (straightened, lines)
    }

    #[test]
    fn numbers_that_are_bunched_up_are_spread_out() {
        // Most are tiny, a few are huge.
        let samples: Vec<_> = (1..=100)
            .map(|rank| sample(&[1.0 / (101 - rank) as f32, 0.5, (rank % 2) as f32], 0.0))
            .collect();
        let straightened = Straightened::new(&samples);
        let places: Vec<_> = samples
            .iter()
            .map(|one| straightened.apply(&one.input))
            .collect();
        for slot in [0, 2] {
            let mean = places.iter().map(|one| one[slot]).sum::<f32>() / 100.0;
            let spread = places.iter().map(|one| one[slot] * one[slot]).sum::<f32>() / 100.0;
            assert!(
                mean.abs() < 0.01 && (spread - 1.0).abs() < 0.05,
                "{mean} {spread}"
            );
        }
        assert!(places.windows(2).all(|two| two[0][0] < two[1][0]));
        // The middle is in the middle, and both ends are as far away.
        assert!(places[49][0].abs() < 0.05, "{}", places[49][0]);
        assert!((places[0][0] + places[99][0]).abs() < 0.1);
        // What never changes says nothing, and nothing is further out than the outermost.
        assert_eq!(places[7][1], 0.0);
        assert_eq!(straightened.apply(&[9.0, 9.0, 9.0])[0], places[99][0]);
        assert_eq!(straightened.apply(&[-9.0, 9.0, 9.0])[0], places[0][0]);
    }

    #[test]
    fn a_line_finds_what_the_answer_depends_on() {
        let mut rng = Rng::seeded(1);
        let samples: Vec<_> = (0..2_000)
            .map(|_| {
                let input = [rng.unit(), rng.unit(), rng.unit()];
                let odds = 6.0 * (input[0] - 0.5) - 3.0 * (input[1] - 0.5);
                let yes = rng.unit() < sigmoid(odds);
                sample(&input, f32::from(u8::from(yes)))
            })
            .collect();
        let (straightened, lines) = draw(Activation::Sigmoid, &samples);
        let says = |input: [f32; 3]| sigmoid(lines[2].logits(&straightened.apply(&input))[0]);
        // Not exactly, because these chances follow a line on another scale.
        for (input, chance) in [
            ([0.8, 0.2, 0.5], 0.937),
            ([0.5, 0.5, 0.1], 0.5),
            ([0.2, 0.5, 0.9], 0.142),
        ] {
            assert!(
                (says(input) - chance).abs() < 0.1,
                "{input:?}: {}",
                says(input)
            );
        }
        // The more they are held back, the smaller they are.
        let size = |lines: &Lines| dot(&lines.weights[0][..3], &lines.weights[0][..3]);
        assert!(lines.windows(2).all(|two| size(&two[0]) < size(&two[1])));
    }

    /// At the best weights, the loss doesn't change with any of them.
    #[test]
    fn nothing_is_left_to_learn() {
        for activation in [Activation::Sigmoid, Activation::Identity] {
            let mut rng = Rng::seeded(2);
            let samples: Vec<_> = (0..300)
                .map(|_| {
                    let input: Vec<_> = (0..12).map(|_| rng.unit()).collect();
                    let sum = input[0] + input[1] * input[2] + 0.5 * rng.unit();
                    let target = match activation {
                        Activation::Sigmoid => f32::from(u8::from(sum > 1.0)),
                        Activation::Identity => sum,
                    };
                    let stakes = vec![Stake {
                        weight: 0.5 + rng.unit(),
                        lean: 0.0,
                    }];
                    EncodedSample {
                        input,
                        target: vec![target],
                        stakes,
                        origin: 0,
                    }
                })
                .collect();
            let (straightened, lines) = draw(activation, &samples);
            for (lines, hold) in lines.iter().zip(HOLDS) {
                let loss = |lines: &Lines| {
                    let losses = samples.iter().map(|one| {
                        let logits = lines.logits(&straightened.apply(&one.input));
                        let factor = if activation == Activation::Identity {
                            0.5
                        } else {
                            1.0
                        };
                        f64::from(factor * sample_loss(activation, &logits, one))
                    });
                    let weights = &lines.weights[0][..12];
                    losses.sum::<f64>() + f64::from(0.5 * hold * dot(weights, weights))
                };
                let best = loss(lines);
                for slot in 0..=12 {
                    for change in [-0.05, 0.05] {
                        let mut other = lines.clone();
                        other.weights[0][slot] += change;
                        assert!(loss(&other) > best - 1e-3, "{activation:?} {hold} {slot}");
                    }
                }
            }
        }
    }

    #[test]
    fn what_can_be_told_apart_does_not_blow_up() {
        let samples: Vec<_> = (0..60)
            .map(|at| sample(&[at as f32, (at % 7) as f32], f32::from(u8::from(at >= 30))))
            .collect();
        let (straightened, lines) = draw(Activation::Sigmoid, &samples);
        for lines in &lines {
            let wrong = samples.iter().filter(|one| {
                let logit = lines.logits(&straightened.apply(&one.input))[0];
                assert!(logit.is_finite());
                (logit > 0.0) != (one.target[0] > 0.5)
            });
            assert!(wrong.count() <= 2);
        }
        // Without anything to learn from, there's still an answer.
        let same = vec![sample(&[1.0], 1.0); 5];
        let (straightened, lines) = draw(Activation::Sigmoid, &same);
        assert!(lines[4].logits(&straightened.apply(&[1.0]))[0] > 3.0);
    }
}
