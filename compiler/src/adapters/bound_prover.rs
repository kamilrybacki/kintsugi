use kintsugi::domain::{FeatureKind, RawLaw};
use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::Region;
use crate::ports::{LawProver, Verdict};

/// Proves laws by bounding the network's output over whole regions of inputs.
///
/// If the bound for a region is not conclusive, the region is cut in half and both halves are
/// looked at again. The bounds include the rounding errors of the actual `f32` forward pass, so a
/// proof is about the code that ships and not about an idealized network.
#[derive(Clone, Copy, Debug)]
pub struct BoundProver {
    /// Regions to look at per law before giving up.
    pub max_regions: usize,
}

impl Default for BoundProver {
    fn default() -> Self {
        Self {
            max_regions: 100_000,
        }
    }
}

impl LawProver for BoundProver {
    fn prove(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        law: &RawLaw,
        region: &Region,
    ) -> Verdict {
        let network = Network::new(weights);
        let mut budget = self.max_regions;
        for (output, &expected) in law.expected.iter().enumerate() {
            // A flag is wrong if this multiple of its logit is positive.
            let sign = if expected > 0.5 { -1.0 } else { 1.0 };
            let mut open = vec![region.clone()];
            while let Some(region) = open.pop() {
                let bound = network.bound(output, sign, &region);
                if bound.value < 0.0 {
                    continue;
                }
                let worst = natural(spec, law, &region, &bound.worst);
                if is_wrong(spec, weights, output, expected, &worst) {
                    return Verdict::Broken { input: worst };
                }
                budget = budget.saturating_sub(1);
                match split(spec, &region, &bound.influence) {
                    Some((left, right)) if budget > 0 => open.extend([left, right]),
                    _ => return Verdict::Undecided { input: worst },
                }
            }
        }
        Verdict::Proven
    }
}

/// The network's parameters in `f64`, where rounding is negligible next to that of `f32`.
struct Network {
    /// From the first hidden layer to the output.
    layers: Vec<Vec<Neuron>>,
}

struct Neuron {
    weights: Vec<f64>,
    bias: f64,
}

struct Bound {
    /// Upper bound of `sign * logit` over the region.
    value: f64,
    /// The corner at which the linear part of the bound is largest.
    worst: Vec<f64>,
    /// How much each input contributes to the uncertainty.
    influence: Vec<f64>,
}

/// What is known about a hidden neuron as long as the input stays within a region.
struct Range {
    /// Bounds of what goes into the ReLU, in exact arithmetic.
    low: f64,
    high: f64,
    /// How far the 32-bit code can be from the exact value.
    error: f64,
    /// Largest value that can come out of the ReLU, including that error.
    top: f64,
    /// Upper bound of how strongly each input can move this neuron.
    reach: Vec<f64>,
}

/// A linear function of the inputs that is never smaller than what it stands in for.
struct Linear {
    slope: Vec<f64>,
    constant: f64,
}

impl Linear {
    /// The corner of a box at which it is largest, and its value there.
    fn maximum(&self, corners: &[(f64, f64)]) -> (Vec<f64>, f64) {
        let worst: Vec<f64> = (self.slope.iter().zip(corners))
            .map(|(slope, (from, to))| if *slope > 0.0 { *to } else { *from })
            .collect();
        let linear: f64 = self.slope.iter().zip(&worst).map(|(a, b)| a * b).sum();
        (worst, self.constant + linear)
    }
}

/// Twice the unit roundoff per operation covers any order of summation.
const ROUNDING: f64 = f32::EPSILON as f64;

impl Neuron {
    /// Rounding error of the sum over all inputs, if `size` is the sum of the absolute values.
    fn rounding(&self, size: f64) -> f64 {
        (self.weights.len() + 3) as f64 * ROUNDING * size
    }

    /// Bounds over a box of inputs, for the first layer.
    fn over(&self, corners: &[(f64, f64)]) -> Range {
        let (mut low, mut high, mut size) = (self.bias, self.bias, self.bias.abs());
        for (w, (from, to)) in self.weights.iter().zip(corners) {
            let (a, b) = (w * from, w * to);
            low += a.min(b);
            high += a.max(b);
            size += a.abs().max(b.abs());
        }
        let reach = self.weights.iter().map(|weight| weight.abs()).collect();
        Range::new(low, high, self.rounding(size), reach)
    }

    /// How far off the 32-bit code can be after a layer about which `below` is known: it starts from
    /// values that are a little off already, and rounds again.
    fn error(&self, below: &[Range]) -> f64 {
        let (mut error, mut size) = (0.0, self.bias.abs());
        for (weight, range) in self.weights.iter().zip(below) {
            error += weight.abs() * range.error;
            size += weight.abs() * range.top;
        }
        error + self.rounding(size)
    }
}

impl Range {
    fn new(low: f64, high: f64, error: f64, reach: Vec<f64>) -> Self {
        Self {
            low,
            high,
            error,
            top: high.max(0.0) + error,
            reach,
        }
    }

    /// Slope and offset of a line above the ReLU, or below it if `factor` is negative. Within the
    /// range, `factor` times the line is never smaller than `factor` times the ReLU.
    fn line(&self, factor: f64) -> (f64, f64) {
        let (low, high) = (self.low, self.high);
        if low >= 0.0 {
            (1.0, 0.0)
        } else if high <= 0.0 {
            (0.0, 0.0)
        } else if factor > 0.0 {
            let line = high / (high - low);
            (line, -line * low)
        } else {
            (f64::from(high > -low), 0.0)
        }
    }

    fn is_open(&self) -> bool {
        self.low < 0.0 && self.high > 0.0
    }
}

impl Network {
    fn new(weights: &WeightArtifact) -> Self {
        let mut params = weights.params.as_slice();
        let widths = weights.shape.widths();
        let layers = (widths.clone().zip(widths.skip(1)))
            .map(|(inputs, neurons)| {
                let (rows, rest) = params.split_at(inputs * neurons);
                let (biases, rest) = rest.split_at(neurons);
                params = rest;
                (rows.chunks_exact(inputs).zip(biases))
                    .map(|(row, &bias)| Neuron {
                        weights: row.iter().map(|&weight| weight.into()).collect(),
                        bias: bias.into(),
                    })
                    .collect()
            })
            .collect();
        Self { layers }
    }

    /// Bounds an output from above. The hidden layers come first, because how to replace a ReLU
    /// depends on what goes into it.
    fn bound(&self, output: usize, sign: f64, region: &Region) -> Bound {
        let corners: Vec<(f64, f64)> = (region.low.iter().zip(&region.high))
            .map(|(&low, &high)| (low.into(), high.into()))
            .collect();
        let (outputs, hidden) = self.layers.split_last().expect("there is an output layer");
        let mut known: Vec<Vec<Range>> = Vec::with_capacity(hidden.len());
        for layer in hidden {
            let ranges = (layer.iter())
                .map(|neuron| match known.last() {
                    None => neuron.over(&corners),
                    Some(below) => {
                        let [high, negated] = [1.0, -1.0].map(|sign| {
                            let (linear, _) = self.above(neuron, sign, &known, &corners);
                            linear.maximum(&corners).1
                        });
                        let reach = combine(&neuron.weights, below, corners.len());
                        Range::new(-negated, high, neuron.error(below), reach)
                    }
                })
                .collect();
            known.push(ranges);
        }

        let output = &outputs[output];
        let error = output.error(known.last().expect("there is a hidden layer"));
        let (linear, mut influence) = self.above(output, sign, &known, &corners);
        let (worst, value) = linear.maximum(&corners);
        for ((influence, slope), (from, to)) in
            (influence.iter_mut().zip(&linear.slope)).zip(&corners)
        {
            *influence += 1e-3 * (slope * (to - from)).abs();
        }
        Bound {
            // The last term keeps a safe distance from the point where a sigmoid rounds to 0.5.
            value: value + 1.01 * error + 1e-6,
            worst,
            influence,
        }
    }

    /// Bounds `sign` times what goes into a neuron from above.
    ///
    /// Replaces every ReLU below it by a line above it (or below, where that is the bad direction),
    /// layer by layer, which leaves a linear function of the inputs. Also says how much of the
    /// uncertainty that brings in is due to each input.
    fn above(
        &self,
        neuron: &Neuron,
        sign: f64,
        known: &[Vec<Range>],
        corners: &[(f64, f64)],
    ) -> (Linear, Vec<f64>) {
        let mut factors: Vec<f64> = neuron.weights.iter().map(|weight| sign * weight).collect();
        let mut constant = sign * neuron.bias;
        let mut influence = vec![0.0; corners.len()];
        for (layer, ranges) in self.layers.iter().zip(known).rev() {
            let mut below = vec![0.0; layer[0].weights.len()];
            for ((neuron, range), &factor) in layer.iter().zip(ranges).zip(&factors) {
                let (line, offset) = range.line(factor);
                constant += factor * (line * neuron.bias + offset);
                for (slope, weight) in below.iter_mut().zip(&neuron.weights) {
                    *slope += factor * line * weight;
                }
                if range.is_open() {
                    for ((influence, reach), (from, to)) in
                        (influence.iter_mut().zip(&range.reach)).zip(corners)
                    {
                        *influence += factor.abs() * reach * (to - from);
                    }
                }
            }
            factors = below;
        }
        let slope = factors;
        (Linear { slope, constant }, influence)
    }
}

/// How strongly each input of the network can move a neuron through the layer below it.
fn combine(weights: &[f64], below: &[Range], inputs: usize) -> Vec<f64> {
    let mut reach = vec![0.0; inputs];
    for (weight, range) in weights.iter().zip(below) {
        if range.high > 0.0 {
            for (sum, reach) in reach.iter_mut().zip(&range.reach) {
                *sum += weight.abs() * reach;
            }
        }
    }
    reach
}

/// Cuts a region in two along the input that matters most. Flags are cut into set and not set.
fn split(spec: &FunctionSpec, region: &Region, influence: &[f64]) -> Option<(Region, Region)> {
    let (slot, _) = influence
        .iter()
        .enumerate()
        .filter(|(slot, _)| region.high[*slot] - region.low[*slot] > 1e-5)
        .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
    let (mut left, mut right) = (region.clone(), region.clone());
    if spec.inputs[slot].kind == FeatureKind::Flag {
        (left.high[slot], right.low[slot]) = (0.0, 1.0);
    } else {
        let middle = (region.low[slot] + region.high[slot]) / 2.0;
        (left.high[slot], right.low[slot]) = (middle, middle);
    }
    Some((left, right))
}

/// The point in natural units, moved back into the law's conditions if rounding pushed it out.
fn natural(spec: &FunctionSpec, law: &RawLaw, region: &Region, point: &[f64]) -> Vec<f32> {
    use kintsugi::domain::Condition;

    let mut input: Vec<f32> = (spec.inputs.iter().zip(point))
        .map(|(feature, &value)| feature.denormalize(value as f32))
        .collect();
    for condition in &law.conditions {
        let slot = spec
            .inputs
            .iter()
            .position(|feature| feature.name == condition.feature())
            .expect("a region only exists for known features");
        match *condition {
            Condition::AtLeast(_, value) => input[slot] = input[slot].max(value),
            Condition::AtMost(_, value) => input[slot] = input[slot].min(value),
            Condition::Is(_) | Condition::IsNot(_) => input[slot] = region.low[slot],
        }
    }
    input
}

fn is_wrong(
    spec: &FunctionSpec,
    weights: &WeightArtifact,
    output: usize,
    expected: f32,
    input: &[f32],
) -> bool {
    let input: Vec<f32> = (spec.inputs.iter().zip(input))
        .map(|(feature, &value)| feature.normalize(value))
        .collect();
    let mut hidden = vec![0.0; weights.shape.neurons()];
    let mut outputs = vec![0.0; weights.shape.outputs];
    weights.network().forward(&input, &mut hidden, &mut outputs);
    (outputs[output] > 0.5) != (expected > 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::SimpleMlpTrainer;
    use crate::domain::{Rng, SAMPLE_SPEC as SPEC};
    use crate::ports::ModelTrainer;
    use kintsugi::domain::Shape;
    use kintsugi::law::{Law, at_least, is, is_not};

    fn prove(weights: &WeightArtifact, law: &RawLaw) -> Verdict {
        let region = Region::of(&SPEC, law).unwrap();
        BoundProver::default().prove(&SPEC, weights, law, &region)
    }

    /// `overloaded = load > threshold`, with the threshold in natural units.
    fn step_at(threshold: f32) -> WeightArtifact {
        let mut weights = WeightArtifact::zeroed(&SPEC);
        let threshold = SPEC.inputs[0].normalize(threshold);
        weights.params[0] = 1.0; // the first neuron passes the load on,
        weights.params[16] = 1.0; // shifted so that it is never negative
        weights.params[24] = 10.0;
        weights.params[32] = -10.0 * (1.0 + threshold);
        weights
    }

    #[test]
    fn true_laws_are_proven_and_false_ones_refuted() {
        let weights = step_at(6.0);
        let above = |load| RawLaw::from(Law::when(at_least("load", load)).returns(true));
        assert_eq!(prove(&weights, &above(6.01)), Verdict::Proven);
        let Verdict::Broken { input } = prove(&weights, &above(5.9)) else {
            panic!("loads between 5.9 and 6 are counterexamples");
        };
        assert!((5.9..=6.0).contains(&input[0]), "{input:?}");

        let idle = Law::when(is("idle")).returns(false).into();
        let Verdict::Broken { input } = prove(&weights, &idle) else {
            panic!("the network ignores `idle`");
        };
        assert_eq!(input[1], 1.0);
    }

    /// The prover must never claim something that trying many inputs disproves.
    #[test]
    fn verdicts_agree_with_brute_force() {
        let trainer = SimpleMlpTrainer::default();
        check_against_brute_force(|seed| trainer.initialize(&SPEC, &mut Rng::seeded(seed)));
    }

    #[test]
    fn verdicts_about_deep_networks_agree_with_brute_force() {
        for hidden in [&[5, 4][..], &[4, 5, 3]] {
            check_against_brute_force(|seed| {
                let shape = Shape::deep(2, hidden, 1);
                let mut rng = Rng::seeded(seed);
                let mut weights = WeightArtifact::zeroed_in(&SPEC, shape);
                weights.params.fill_with(|| rng.between(-1.5, 1.5));
                weights
            });
        }
    }

    /// Bounds have to hold for whatever the 32-bit code computes, not only for the exact result.
    #[test]
    fn no_logit_is_above_its_bound() {
        for seed in 0..200 {
            let mut rng = Rng::seeded(seed);
            let shape = [&[6][..], &[5, 4], &[4, 5, 3]].map(|hidden| Shape::deep(2, hidden, 1))
                [seed as usize % 3];
            let mut weights = WeightArtifact::zeroed_in(&SPEC, shape);
            weights.params.fill_with(|| rng.between(-2.0, 2.0));
            let corner = [rng.between(-1.0, 0.8), rng.between(0.0, 0.8)];
            let size = rng.between(0.001, 0.2);
            let region = Region {
                low: corner.to_vec(),
                high: corner.map(|low| low + size).to_vec(),
            };
            let network = Network::new(&weights);
            let [above, below] = [1.0, -1.0].map(|sign| network.bound(0, sign, &region).value);
            for _ in 0..500 {
                let input = corner.map(|low| low + rng.unit() * size);
                let (mut hidden, mut logit) = (vec![0.0; shape.neurons()], [0.0]);
                (weights.network()).logits(&input, &mut hidden, &mut logit);
                let logit = f64::from(logit[0]);
                assert!(-below <= logit && logit <= above, "seed {seed}");
            }
        }
    }

    fn check_against_brute_force(weights_for: impl Fn(u64) -> WeightArtifact) {
        let laws: [RawLaw; 4] = [
            Law::when(is("idle")).returns(false).into(),
            Law::when(is_not("idle")).returns(true).into(),
            Law::when(at_least("load", 8.0)).returns(true).into(),
            Law::when(at_least("load", 5.0))
                .and(is("idle"))
                .returns(false)
                .into(),
        ];
        let (mut proven, mut broken) = (0, 0);
        for seed in 0..300 {
            let weights = weights_for(seed);
            for law in &laws {
                let region = Region::of(&SPEC, law).unwrap();
                match prove(&weights, law) {
                    Verdict::Proven => {
                        proven += 1;
                        for step in 0..=2_000 {
                            for idle in [0.0, 1.0] {
                                let input = [step as f32 / 200.0, idle];
                                let encoded = [SPEC.inputs[0].normalize(input[0]), idle];
                                if region.contains(&encoded) {
                                    let expected = law.expected[0];
                                    assert!(!is_wrong(&SPEC, &weights, 0, expected, &input));
                                }
                            }
                        }
                    }
                    Verdict::Broken { input } => {
                        broken += 1;
                        assert!(is_wrong(&SPEC, &weights, 0, law.expected[0], &input));
                    }
                    Verdict::Undecided { input } => {
                        // Untrained networks can be exactly on the fence somewhere.
                        let mut hidden = vec![0.0; weights.shape.neurons()];
                        let mut logit = [0.0];
                        let encoded = [SPEC.inputs[0].normalize(input[0]), input[1]];
                        let network = weights.network();
                        network.logits(&encoded, &mut hidden, &mut logit);
                        assert!(logit[0].abs() < 1e-4, "{law} undecided at {input:?}");
                    }
                    Verdict::Rejected { reason } => unreachable!("{reason}"),
                }
            }
        }
        assert!(
            proven > 100 && broken > 100,
            "{proven} proven, {broken} broken"
        );
    }

    #[test]
    fn an_indecisive_network_is_not_called_proven() {
        // All zeros: the probability is exactly 0.5 everywhere, which reads as `false`.
        let weights = WeightArtifact::zeroed(&SPEC);
        let law = Law::when(is("idle")).returns(false).into();
        assert!(matches!(prove(&weights, &law), Verdict::Undecided { .. }));
        let law = Law::when(is("idle")).returns(true).into();
        assert!(matches!(prove(&weights, &law), Verdict::Broken { .. }));
    }
}
