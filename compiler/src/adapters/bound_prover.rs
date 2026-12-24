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
    /// Weights and bias of each hidden neuron.
    hidden: Vec<(Vec<f64>, f64)>,
    /// Weights and bias of each output neuron.
    output: Vec<(Vec<f64>, f64)>,
}

struct Bound {
    /// Upper bound of `sign * logit` over the region.
    value: f64,
    /// The corner at which the linear part of the bound is largest.
    worst: Vec<f64>,
    /// How much each input contributes to the uncertainty.
    influence: Vec<f64>,
}

impl Network {
    fn new(weights: &WeightArtifact) -> Self {
        let shape = weights.shape;
        let (hidden, output) = weights.params.split_at(shape.hidden * (shape.inputs + 1));
        let layer = |params: &[f32], inputs: usize, neurons: usize| {
            let (rows, biases) = params.split_at(inputs * neurons);
            rows.chunks_exact(inputs)
                .zip(biases)
                .map(|(row, &bias)| (row.iter().map(|&w| w.into()).collect(), bias.into()))
                .collect()
        };
        Self {
            hidden: layer(hidden, shape.inputs, shape.hidden),
            output: layer(output, shape.hidden, shape.outputs),
        }
    }

    /// Replaces every ReLU by a line above it (or below, where that is the bad direction), which
    /// leaves a linear function of the inputs whose maximum over a box is easy to find.
    fn bound(&self, output: usize, sign: f64, region: &Region) -> Bound {
        // Twice the unit roundoff per operation covers any order of summation.
        const ROUNDING: f64 = f32::EPSILON as f64;
        let inputs = region.low.len();
        let corners: Vec<(f64, f64)> = (region.low.iter().zip(&region.high))
            .map(|(&low, &high)| (low.into(), high.into()))
            .collect();
        let (outgoing, bias) = &self.output[output];

        let mut slope = vec![0.0; inputs];
        let mut constant = sign * bias;
        let mut influence = vec![0.0; inputs];
        let mut error = 0.0;
        let mut magnitude = bias.abs();
        for ((row, bias), weight) in self.hidden.iter().zip(outgoing) {
            let (mut low, mut high, mut size) = (*bias, *bias, bias.abs());
            for (w, (from, to)) in row.iter().zip(&corners) {
                let (a, b) = (w * from, w * to);
                low += a.min(b);
                high += a.max(b);
                size += a.abs().max(b.abs());
            }
            let neuron_error = (inputs + 3) as f64 * ROUNDING * size;
            error += weight.abs() * neuron_error;
            magnitude += weight.abs() * (high.max(0.0) + neuron_error);

            let factor = sign * weight;
            let (line, offset) = if low >= 0.0 {
                (1.0, 0.0)
            } else if high <= 0.0 {
                (0.0, 0.0)
            } else if factor > 0.0 {
                let line = high / (high - low);
                (line, -line * low)
            } else {
                (f64::from(high > -low), 0.0)
            };
            constant += factor * (line * bias + offset);
            for ((slope, influence), (w, (from, to))) in
                (slope.iter_mut().zip(&mut influence)).zip(row.iter().zip(&corners))
            {
                *slope += factor * line * w;
                if low < 0.0 && high > 0.0 {
                    *influence += (factor * w).abs() * (to - from);
                }
            }
        }
        error += (outgoing.len() + 3) as f64 * ROUNDING * magnitude;

        let worst: Vec<f64> = (slope.iter().zip(&corners))
            .map(|(slope, (from, to))| if *slope > 0.0 { *to } else { *from })
            .collect();
        let linear: f64 = slope.iter().zip(&worst).map(|(a, b)| a * b).sum();
        for ((influence, slope), (from, to)) in influence.iter_mut().zip(&slope).zip(&corners) {
            *influence += 1e-3 * (slope * (to - from)).abs();
        }
        Bound {
            // The last term keeps a safe distance from the point where a sigmoid rounds to 0.5.
            value: constant + linear + 1.01 * error + 1e-6,
            worst,
            influence,
        }
    }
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
    let mut hidden = vec![0.0; weights.shape.hidden];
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
            let mut rng = Rng::seeded(seed);
            let weights = SimpleMlpTrainer::default().initialize(&SPEC, &mut rng);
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
                        let [mut hidden, mut logit] = [vec![0.0; 8], vec![0.0]];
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
