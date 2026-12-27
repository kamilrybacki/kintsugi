use kintsugi::domain::{Condition, Feature, FeatureKind, RawLaw};
use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::Region;

/// Regions per output before a proof counts as too complicated.
const MAX_REGIONS: usize = 4096;

/// How far the 32-bit forward pass can be from the exact result, per neuron.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tolerance {
    pub(super) hidden: f64,
    pub(super) output: f64,
}

impl Tolerance {
    /// Counts operations, like the bound in `BoundProver`, but once for all inputs and including
    /// the scaling of the inputs.
    pub(super) fn of<'a>(
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        regions: impl Iterator<Item = &'a Region> + Clone,
    ) -> Self {
        // Twice the unit roundoff per operation covers any order of summation.
        const ROUNDING: f64 = f32::EPSILON as f64;
        // Operations it takes to scale a number to -1..1.
        const SCALING: f64 = 5.0;

        let network = Network::new(weights);
        let largest: Vec<f64> = (spec.inputs.iter().enumerate())
            .map(|(slot, feature)| match feature.kind {
                FeatureKind::Real => (regions.clone())
                    .map(|region| region.low[slot].abs().max(region.high[slot].abs()).into())
                    .fold(0.0, f64::max),
                FeatureKind::Flag | FeatureKind::Range { .. } => 1.0,
            })
            .collect();
        let size = |neuron: &Neuron| -> f64 {
            (neuron.weights.iter().zip(&largest))
                .map(|(weight, largest)| weight.abs() * largest)
                .sum()
        };
        let hidden = (network.hidden.iter())
            .map(|neuron| {
                let size = size(neuron);
                let steps = (spec.inputs.len() + 3) as f64;
                ROUNDING * (steps * (size + neuron.bias.abs()) + SCALING * size)
            })
            .fold(0.0, f64::max);
        let output = (network.output.iter())
            .map(|neuron| {
                let inflow: f64 = (neuron.weights.iter().zip(&network.hidden))
                    .map(|(weight, from)| weight.abs() * (size(from) + from.bias.abs() + hidden))
                    .sum();
                (network.hidden.len() + 3) as f64 * ROUNDING * (inflow + neuron.bias.abs())
            })
            .fold(0.0, f64::max);
        Self {
            hidden: round_up(hidden, 40),
            // Keeps a safe distance from the point where a sigmoid rounds to 0.5.
            output: round_up(output + 1e-6, 40),
        }
    }
}

/// The straight line that stands in for one ReLU.
#[derive(Clone, Copy, Debug)]
pub(super) struct Line {
    pub(super) slope: f64,
    pub(super) offset: f64,
}

/// How to convince the checker in `Kintsugi.lean`.
#[derive(Clone, Debug)]
pub(super) enum Certificate {
    Lines(Vec<Line>),
    Split {
        slot: usize,
        at: f64,
        below: Box<Certificate>,
        above: Box<Certificate>,
    },
}

impl Certificate {
    pub(super) fn find(
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        output: usize,
        expected: bool,
        law: &RawLaw,
        tolerance: &Tolerance,
    ) -> Option<Self> {
        let bounds: Vec<_> = (spec.inputs.iter())
            .map(|feature| bounds(feature, law))
            .collect();
        let search = Search {
            spec,
            network: Network::new(weights),
            output,
            sign: if expected { -1.0 } else { 1.0 },
            tolerance: *tolerance,
        };
        search.region(&bounds, &mut MAX_REGIONS.clone())
    }
}

/// What the network sees of a feature under a law.
///
/// Not taken from [`Region`], whose bounds are rounded to 32 bits. Lean works with the exact ones.
fn bounds(feature: &Feature, law: &RawLaw) -> (f64, f64) {
    let scale = |value: f32| match feature.kind {
        FeatureKind::Range { min, max } => {
            let (min, max) = (f64::from(min), f64::from(max));
            (f64::from(value).clamp(min, max) - min) / (max - min) * 2.0 - 1.0
        }
        FeatureKind::Flag | FeatureKind::Real => value.into(),
    };
    let start = match feature.kind {
        FeatureKind::Flag => (0.0, 1.0),
        FeatureKind::Range { .. } => (-1.0, 1.0),
        FeatureKind::Real => (f64::NEG_INFINITY, f64::INFINITY),
    };
    (law.conditions.iter())
        .filter(|condition| condition.feature() == feature.name)
        .fold(
            start,
            |(low, high): (f64, f64), condition| match *condition {
                Condition::Is(_) => (1.0, high),
                Condition::IsNot(_) => (low, 0.0),
                Condition::AtLeast(_, value) => (low.max(scale(value)), high),
                Condition::AtMost(_, value) => (low, high.min(scale(value))),
            },
        )
}

struct Neuron {
    weights: Vec<f64>,
    bias: f64,
}

struct Network {
    hidden: Vec<Neuron>,
    output: Vec<Neuron>,
}

impl Network {
    fn new(weights: &WeightArtifact) -> Self {
        let shape = weights.shape;
        let (hidden, output) = weights
            .params
            .split_at(shape.neurons() * (shape.inputs + 1));
        let layer = |params: &[f32], inputs: usize, neurons: usize| {
            let (rows, biases) = params.split_at(inputs * neurons);
            (rows.chunks_exact(inputs).zip(biases))
                .map(|(row, &bias)| Neuron {
                    weights: row.iter().map(|&weight| weight.into()).collect(),
                    bias: bias.into(),
                })
                .collect()
        };
        Self {
            hidden: layer(hidden, shape.inputs, shape.neurons()),
            output: layer(output, shape.neurons(), shape.outputs),
        }
    }
}

struct Search<'a> {
    spec: &'a FunctionSpec,
    network: Network,
    output: usize,
    /// The law is broken where this multiple of the logit is positive.
    sign: f64,
    tolerance: Tolerance,
}

impl Search<'_> {
    fn region(&self, bounds: &[(f64, f64)], budget: &mut usize) -> Option<Certificate> {
        *budget = budget.checked_sub(1)?;
        let output = &self.network.output[self.output];
        let mut slopes = vec![0.0; bounds.len()];
        let mut influence = vec![0.0; bounds.len()];
        let mut total = self.sign * output.bias + self.tolerance.output;
        let mut lines = Vec::with_capacity(self.network.hidden.len());

        for (neuron, weight) in self.network.hidden.iter().zip(&output.weights) {
            let (mut low, mut high) = (neuron.bias, neuron.bias);
            for (weight, (from, to)) in neuron.weights.iter().zip(bounds) {
                low += (weight * from).min(weight * to);
                high += (weight * from).max(weight * to);
            }
            let factor = self.sign * weight;
            let line = stand_in(factor, low, high);
            total += factor * (line.slope * neuron.bias + line.offset);
            total += factor.abs() * self.tolerance.hidden;
            for (slot, weight) in neuron.weights.iter().enumerate() {
                slopes[slot] += factor * line.slope * weight;
                if low < 0.0 && high > 0.0 {
                    influence[slot] += (factor * weight).abs() * (bounds[slot].1 - bounds[slot].0);
                }
            }
            lines.push(line);
        }
        total += (slopes.iter().zip(bounds))
            .map(|(slope, (from, to))| (slope * from).max(slope * to))
            .sum::<f64>();
        // Far more than what `f64` gets wrong here.
        if total < -1e-9 {
            return Some(Certificate::Lines(lines));
        }

        let slot = (0..bounds.len())
            .filter(|&slot| bounds[slot].1 - bounds[slot].0 > 1e-4)
            .max_by(|&a, &b| influence[a].total_cmp(&influence[b]))?;
        let (from, to) = bounds[slot];
        let is_flag = self.spec.inputs[slot].kind == FeatureKind::Flag;
        let at = round_up((from + to) / 2.0, 20);
        let mut half = |bound| {
            let mut bounds = bounds.to_vec();
            bounds[slot] = bound;
            self.region(&bounds, budget).map(Box::new)
        };
        let below = half(if is_flag { (0.0, 0.0) } else { (from, at) })?;
        let above = half(if is_flag { (1.0, 1.0) } else { (at, to) })?;
        Some(Certificate::Split {
            slot,
            at,
            below,
            above,
        })
    }
}

/// A line above the ReLU between `low` and `high`, or below it if the neuron counts negatively.
///
/// Rounded to fractions Lean can handle quickly, always to the safe side.
fn stand_in(factor: f64, low: f64, high: f64) -> Line {
    const MARGIN: f64 = 1e-8;
    if factor < 0.0 {
        let slope = f64::from(high > -low);
        return Line { slope, offset: 0.0 };
    }
    let slope = if low > MARGIN {
        1.0
    } else if high < MARGIN {
        0.0
    } else {
        round_up(high / (high - low), 20).min(1.0)
    };
    let needed = (-slope * low).max((1.0 - slope) * high);
    let offset = if needed < -MARGIN || (slope == 1.0 && low > MARGIN) {
        0.0
    } else {
        round_up(needed.max(0.0) + MARGIN, 40)
    };
    Line { slope, offset }
}

/// The next multiple of `2^-shift`.
fn round_up(value: f64, shift: i32) -> f64 {
    let scale = f64::from(shift).exp2();
    (value * scale).ceil() / scale
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::SimpleMlpTrainer;
    use crate::domain::{Rng, SAMPLE_SPEC as SPEC};
    use crate::ports::ModelTrainer;

    /// The one number Lean has to take on trust.
    #[test]
    fn real_rounding_stays_within_the_tolerance() {
        let (mut rng, mut largest) = (Rng::seeded(3), 0.0_f64);
        for _ in 0..300 {
            let mut weights = SimpleMlpTrainer::default().initialize(&SPEC, &mut rng);
            for value in &mut weights.params {
                *value = *value * 4.0 + rng.between(-1.0, 1.0);
            }
            let exact = Network::new(&weights);
            let tolerance = Tolerance::of(&SPEC, &weights, std::iter::empty());
            for _ in 0..300 {
                let input = [rng.between(-1.0, 11.0), f32::from(rng.unit() < 0.5)];
                let seen = [SPEC.inputs[0].normalize(input[0]), input[1]];
                let (mut hidden, mut output) = (vec![0.0; 8], vec![0.0]);
                weights.network().logits(&seen, &mut hidden, &mut output);

                let load = f64::from(input[0]).clamp(0.0, 10.0) / 10.0 * 2.0 - 1.0;
                let sum = |neuron: &Neuron, inputs: &[f64]| -> f64 {
                    let products = neuron.weights.iter().zip(inputs).map(|(w, x)| w * x);
                    products.sum::<f64>() + neuron.bias
                };
                for (neuron, &actual) in exact.hidden.iter().zip(&hidden) {
                    let expected = sum(neuron, &[load, input[1].into()]).max(0.0);
                    let off = (expected - f64::from(actual)).abs();
                    assert!(off <= tolerance.hidden, "{off} > {}", tolerance.hidden);
                    largest = largest.max(off / tolerance.hidden);
                }
                let hidden: Vec<f64> = hidden.iter().map(|&value| value.into()).collect();
                let off = (sum(&exact.output[0], &hidden) - f64::from(output[0])).abs();
                assert!(off <= tolerance.output, "{off} > {}", tolerance.output);
            }
        }
        // Not so generous that the comparison above means nothing.
        assert!(largest > 0.02, "{largest}");
    }
}
