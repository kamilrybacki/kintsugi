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
    /// Optimizer updates applied so far.
    pub updates: i32,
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
            updates: 0,
            rng,
        }
    }
}
