use nemalite::WeightArtifact;
use nemalite::domain::Activation;
use nemalite::inference::{exp, ln_1p};

use super::{EncodedSample, Stake};

/// Mean loss over all outputs of one sample, computed from logits.
///
/// Binary cross-entropy behind a sigmoid, squared error otherwise.
pub fn loss(activation: Activation, logits: &[f32], target: &[f32]) -> f32 {
    let sum: f32 = logits
        .iter()
        .zip(target)
        .map(|(&z, &t)| match activation {
            // Equal to -t*ln(p) - (1-t)*ln(1-p), without overflowing for large |z|.
            Activation::Sigmoid => z.max(0.0) - z * t + ln_1p(exp(-z.abs())),
            Activation::Identity => (z - t) * (z - t),
        })
        .sum();
    sum / logits.len() as f32
}

/// [`loss`] of one sample, going by what is at stake.
pub fn sample_loss(activation: Activation, logits: &[f32], sample: &EncodedSample) -> f32 {
    if sample.stakes.is_empty() {
        return loss(activation, logits, &sample.target);
    }
    let parts = (logits.iter().zip(&sample.target)).zip(&sample.stakes);
    let sum: f32 = parts
        .map(|((&z, &t), &Stake { weight, lean })| weight * loss(activation, &[z - lean], &[t]))
        .sum();
    sum / logits.len() as f32
}

/// [`sample_loss`] of a network for every sample.
pub fn losses(weights: &WeightArtifact, samples: &[EncodedSample]) -> Vec<f32> {
    let network = weights.network();
    let mut hidden = vec![0.0; weights.shape.hidden];
    let mut logits = vec![0.0; weights.shape.outputs];
    (samples.iter())
        .map(|sample| {
            network.logits(&sample.input, &mut hidden, &mut logits);
            sample_loss(weights.activation, &logits, sample)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        let ln2 = std::f32::consts::LN_2;
        assert!((loss(Activation::Sigmoid, &[0.0], &[1.0]) - ln2).abs() < 1e-6);
        assert_eq!(loss(Activation::Identity, &[3.0, 1.0], &[1.0, 1.0]), 2.0);
    }

    #[test]
    fn extreme_logits_stay_finite() {
        assert_eq!(loss(Activation::Sigmoid, &[1e4], &[1.0]), 0.0);
        assert_eq!(loss(Activation::Sigmoid, &[-1e4], &[1.0]), 1e4);
    }
}
