use crate::domain::{Activation, Shape, WeightArtifact};
use crate::encoding::{FeatureDecode, FeatureEncode, answer};
use crate::inference::Packed;

/// Numbers of all layers together that fit on the stack, which is far more than usual.
const ON_THE_STACK: usize = 96;

/// Weights that are ready to answer with.
pub(super) struct Ready {
    shape: Shape,
    activation: Activation,
    /// In the order that [`Packed`] needs.
    params: Vec<f32>,
}

impl From<&WeightArtifact> for Ready {
    fn from(weights: &WeightArtifact) -> Self {
        Self {
            shape: weights.shape,
            activation: weights.activation,
            params: weights.packed(),
        }
    }
}

impl Ready {
    pub(super) fn answer<I: FeatureEncode, O: FeatureDecode>(&self, input: &I) -> O {
        let Shape {
            inputs,
            hidden,
            outputs,
            ..
        } = self.shape;
        let size = inputs + hidden + outputs;
        let (mut stack, mut heap);
        let space = if size <= ON_THE_STACK {
            stack = [0.0; ON_THE_STACK];
            &mut stack[..size]
        } else {
            heap = vec![0.0; size];
            &mut heap[..]
        };
        let (features, rest) = space.split_at_mut(inputs);
        let (hidden, output) = rest.split_at_mut(hidden);
        let network = Packed::new(self.shape, self.activation, &self.params);
        answer(network, input, [features, hidden, output])
    }
}
