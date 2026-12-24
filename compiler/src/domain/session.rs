use kintsugi::WeightArtifact;

use super::Rng;

/// Weights in training plus the optimizer state that has to survive between steps.
#[derive(Clone, Debug)]
pub struct TrainingSession {
    pub weights: WeightArtifact,
    /// Running mean of the gradient, one per parameter.
    pub first_moment: Vec<f32>,
    /// Running mean of the squared gradient, one per parameter.
    pub second_moment: Vec<f32>,
    /// Decay rates of the two moments, each raised to the number of updates so far.
    pub decay: [f32; 2],
    /// Source of mini-batch order.
    pub rng: Rng,
}

impl TrainingSession {
    pub fn new(weights: WeightArtifact, rng: Rng) -> Self {
        let params = weights.params.len();
        Self {
            weights,
            first_moment: vec![0.0; params],
            second_moment: vec![0.0; params],
            decay: [1.0; 2],
            rng,
        }
    }
}
