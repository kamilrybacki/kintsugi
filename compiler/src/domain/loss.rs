use kintsugi::WeightArtifact;
use kintsugi::domain::Activation;
use kintsugi::inference::{exp, ln_1p, sigmoid};

use super::EncodedSample;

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

/// [`loss`] of a network for every sample.
pub fn losses(weights: &WeightArtifact, samples: &[EncodedSample]) -> Vec<f32> {
    let network = weights.network();
    let mut hidden = vec![0.0; weights.shape.neurons()];
    let mut logits = vec![0.0; weights.shape.outputs];
    (samples.iter())
        .map(|sample| {
            network.logits(&sample.input, &mut hidden, &mut logits);
            loss(weights.activation, &logits, &sample.target)
        })
        .collect()
}

/// Derivative of [`loss`] with respect to each logit, written to `out`.
pub fn loss_gradient(activation: Activation, logits: &[f32], target: &[f32], out: &mut [f32]) {
    let outputs = logits.len() as f32;
    for ((slot, &z), &t) in out.iter_mut().zip(logits).zip(target) {
        *slot = match activation {
            Activation::Sigmoid => sigmoid(z) - t,
            Activation::Identity => 2.0 * (z - t),
        } / outputs;
    }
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
