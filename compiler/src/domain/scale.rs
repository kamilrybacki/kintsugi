use nemalite::WeightArtifact;

use super::EncodedSample;

/// Smallest spread of an input that counts as one. What hardly ever changes shouldn't be blown up.
const LEAST_SPREAD: f32 = 0.05;

/// Where the inputs of some samples lie, and how far they are spread.
///
/// Training is easier if every input is around 0 and about 1 away from it. Real ones rarely are: most
/// numbers sit at one end of their range. So a network learns from scaled inputs, and afterwards its first
/// layer takes over the scaling. Nobody who uses the network notices.
#[derive(Clone, Debug, PartialEq)]
pub struct Scale {
    /// Mean and spread of each input.
    inputs: Vec<(f32, f32)>,
}

impl Scale {
    pub fn of(samples: &[EncodedSample]) -> Self {
        let count = samples.len().max(1) as f32;
        let width = samples.first().map_or(0, |one| one.input.len());
        let inputs = (0..width).map(|i| {
            let values = || samples.iter().map(|one| one.input[i]);
            let mean = values().sum::<f32>() / count;
            let squares = values().map(|value| (value - mean) * (value - mean));
            let spread = (squares.sum::<f32>() / count).sqrt();
            (mean, spread.max(LEAST_SPREAD))
        });
        Self {
            inputs: inputs.collect(),
        }
    }

    /// How many inputs there are.
    pub fn width(&self) -> usize {
        self.inputs.len()
    }

    pub fn apply(&self, samples: &[EncodedSample]) -> Vec<EncodedSample> {
        let scaled = |sample: &EncodedSample| EncodedSample {
            input: (sample.input.iter().zip(&self.inputs))
                .map(|(value, (mean, spread))| (value - mean) / spread)
                .collect(),
            ..sample.clone()
        };
        samples.iter().map(scaled).collect()
    }

    /// Weights that make of ordinary inputs what `weights` make of scaled ones, apart from rounding.
    pub fn fold(&self, weights: &WeightArtifact) -> WeightArtifact {
        let mut weights = weights.clone();
        let width = self.inputs.len();
        let neurons = weights.shape.hidden_layers()[0];
        let (first, biases) = weights.params[..(width + 1) * neurons].split_at_mut(width * neurons);
        for (row, bias) in first.chunks_exact_mut(width).zip(biases) {
            for (weight, (mean, spread)) in row.iter_mut().zip(&self.inputs) {
                *weight /= spread;
                *bias -= *weight * mean;
            }
        }
        weights
    }

    /// The other way round: weights that make of scaled inputs what `weights` make of ordinary ones.
    pub fn unfold(&self, weights: &WeightArtifact) -> WeightArtifact {
        let mut weights = weights.clone();
        let width = self.inputs.len();
        let neurons = weights.shape.hidden_layers()[0];
        let (first, biases) = weights.params[..(width + 1) * neurons].split_at_mut(width * neurons);
        for (row, bias) in first.chunks_exact_mut(width).zip(biases) {
            for (weight, (mean, spread)) in row.iter_mut().zip(&self.inputs) {
                *bias += *weight * mean;
                *weight *= spread;
            }
        }
        weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{InputSampler, RawSample, Rng, SAMPLE_SPEC as SPEC};
    use nemalite::domain::Shape;

    #[test]
    fn the_first_layer_takes_over_the_scaling() {
        let inputs = InputSampler::seeded(1).random(&SPEC, 50);
        let samples = inputs.into_iter().map(|input| RawSample::new(input, [0.0]));
        let samples: Vec<_> = samples.map(|one| one.encode(&SPEC).unwrap()).collect();
        let scale = Scale::of(&samples);
        let mut rng = Rng::seeded(2);
        for shape in [Shape::new(2, 7, 1), Shape::deep(2, &[5, 3], 1)] {
            let mut weights = WeightArtifact::zeroed_in(&SPEC, shape);
            weights.params.fill_with(|| rng.between(-2.0, 2.0));
            let folded = scale.fold(&weights);
            for (plain, scaled) in samples.iter().zip(scale.apply(&samples)) {
                let answer = |weights: &WeightArtifact, input: &[f32]| {
                    let mut hidden = vec![0.0; weights.shape.hidden];
                    let mut logits = [0.0];
                    weights.network().logits(input, &mut hidden, &mut logits);
                    logits[0]
                };
                let (a, b) = (
                    answer(&folded, &plain.input),
                    answer(&weights, &scaled.input),
                );
                assert!((a - b).abs() < 1e-3, "{a} and {b}");
            }
            let unfolded = scale.unfold(&folded).params;
            for (a, b) in unfolded.iter().zip(&weights.params) {
                assert!((a - b).abs() < 1e-4, "{a} and {b}");
            }
        }
    }

    #[test]
    fn an_input_that_never_changes_does_no_harm() {
        let samples = [EncodedSample {
            input: vec![0.3],
            target: vec![1.0],
            stakes: vec![],
            origin: 0,
        }];
        let scaled = Scale::of(&samples).apply(&samples);
        assert_eq!(scaled[0].input, [0.0]);
    }
}
