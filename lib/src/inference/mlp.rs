use super::math::sigmoid;
use crate::domain::{Activation, Shape, WeightArtifact};

/// A multilayer perceptron borrowing its parameters. With one hidden layer it computes
/// `output = activation(W2 * relu(W1 * input + b1) + b2)`, and every further one works like the first. If the
/// inputs are cut into [pieces](Shape::pieces), those take the place of `input`.
///
/// Weights are stored row by row, one row per neuron, so evaluating a neuron walks memory linearly.
#[derive(Clone, Copy, Debug)]
pub struct Mlp<'a> {
    shape: Shape,
    activation: Activation,
    params: &'a [f32],
}

impl<'a> Mlp<'a> {
    /// # Panics
    /// If `params` does not hold exactly [`Shape::param_count`] values.
    #[inline]
    pub fn new(shape: Shape, activation: Activation, params: &'a [f32]) -> Self {
        assert_eq!(params.len(), shape.param_count(), "parameter count");
        Self {
            shape,
            activation,
            params,
        }
    }

    /// Runs the network. `hidden` is scratch space for [`Shape::hidden`] values. It ends up holding
    /// the activations of all hidden layers, one layer after the other.
    ///
    /// # Panics
    /// If a slice does not match the shape.
    #[inline]
    pub fn forward(&self, input: &[f32], hidden: &mut [f32], output: &mut [f32]) {
        self.logits(input, hidden, output);
        if self.activation == Activation::Sigmoid {
            for value in output {
                *value = sigmoid(*value);
            }
        }
    }

    /// Like [`forward`](Self::forward), but stops before the output activation.
    #[inline]
    pub fn logits(&self, input: &[f32], hidden: &mut [f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.shape.inputs, "input width");
        assert_eq!(hidden.len(), self.shape.hidden, "hidden width");
        assert_eq!(output.len(), self.shape.outputs, "output width");

        let (pieces, ahead) = hidden.split_at_mut(self.shape.pieces);
        let params = cut(self.params, input, pieces);
        let from = if pieces.is_empty() { input } else { pieces };
        let (mut from, mut params, mut ahead) = (from, params, ahead);
        for &neurons in self.shape.hidden_layers() {
            let (values, rest) = ahead.split_at_mut(neurons);
            params = layer(params, from, values);
            for value in values.iter_mut() {
                *value = value.max(0.0);
            }
            (from, ahead) = (values, rest);
        }
        layer(params, from, output);
    }
}

impl WeightArtifact {
    /// The network with these weights, ready to compute.
    pub fn network(&self) -> Mlp<'_> {
        Mlp::new(self.shape, self.activation, &self.params)
    }
}

/// Says of each piece how far its input has come in it, from 0 to 1, and returns the parameters of the layers.
#[inline(always)]
pub(super) fn cut<'a>(params: &'a [f32], input: &[f32], pieces: &mut [f32]) -> &'a [f32] {
    let (which, rest) = params.split_at(pieces.len());
    let (begins, rest) = rest.split_at(pieces.len());
    let (steepness, rest) = rest.split_at(pieces.len());
    for (piece, which) in pieces.iter_mut().zip(which) {
        *piece = input[*which as usize];
    }
    for ((piece, begin), steepness) in pieces.iter_mut().zip(begins).zip(steepness) {
        *piece = ((*piece - begin) * steepness).clamp(0.0, 1.0);
    }
    rest
}

/// Computes one layer from the parameters at the start of `params` and returns the rest of them.
#[inline]
fn layer<'a>(params: &'a [f32], input: &[f32], output: &mut [f32]) -> &'a [f32] {
    let (weights, rest) = params.split_at(input.len() * output.len());
    let (biases, rest) = rest.split_at(output.len());
    let rows = weights.chunks_exact(input.len());
    for ((value, row), bias) in output.iter_mut().zip(rows).zip(biases) {
        *value = dot(row, input) + bias;
    }
    rest
}

/// Dot product with a fixed number of accumulators.
///
/// The compiler may not reorder float additions on its own, so the lanes spell out an order that
/// maps directly to SIMD. The order is the same on every target, and so is the result.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;

    let (a_chunks, a_rest) = a.as_chunks::<LANES>();
    let (b_chunks, b_rest) = b.as_chunks::<LANES>();
    let tail: f32 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();

    let mut lanes = [0.0; LANES];
    for (a, b) in a_chunks.iter().zip(b_chunks) {
        for lane in 0..LANES {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
    }

    #[test]
    fn dot_covers_full_lanes_and_remainder() {
        for len in [0, 1, 7, 8, 9, 16, 31] {
            let a: Vec<f32> = (0..len).map(|i| i as f32).collect();
            let b: Vec<f32> = (0..len).map(|i| (i % 3) as f32 - 1.0).collect();
            let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            assert_eq!(dot(&a, &b), expected, "length {len}");
        }
    }

    #[test]
    fn forward_pass_matches_hand_calculation() {
        #[rustfmt::skip]
        let params = [
            1.0, 2.0,   // hidden neuron 0
            -1.0, 1.0,  // hidden neuron 1
            0.5, -3.0,  // hidden biases
            2.0, 10.0,  // output neuron
            -1.0,       // output bias
        ];
        let shape = Shape::new(2, 2, 1);
        let (mut hidden, mut output) = ([0.0; 2], [0.0; 1]);

        // Hidden: relu(1*3 + 2*4 + 0.5) = 11.5 and relu(-3 + 4 - 3) = 0. Output: 2*11.5 - 1 = 22.
        Mlp::new(shape, Activation::Identity, &params).forward(
            &[3.0, 4.0],
            &mut hidden,
            &mut output,
        );
        assert_eq!(hidden, [11.5, 0.0]);
        assert_eq!(output, [22.0]);

        // Hidden: relu(0.5) = 0.5 and relu(-3) = 0. Logit: 2*0.5 - 1 = 0.
        Mlp::new(shape, Activation::Sigmoid, &params).forward(
            &[0.0, 0.0],
            &mut hidden,
            &mut output,
        );
        close(output[0], 0.5);
    }

    #[test]
    fn pieces_say_how_far_a_value_has_come() {
        #[rustfmt::skip]
        let params = [
            1.0, 1.0, 0.0,  // which input
            0.0, 2.0, -1.0, // where it begins
            0.5, 1.0, 0.5,  // how steep it is
            1.0, 10.0, 100.0, 0.0, // a neuron and its bias
            1.0, 0.0,       // the output and its bias
        ];
        let shape = Shape::new(2, 1, 1).with_pieces(3);
        let ask = |input: [f32; 2]| {
            let (mut hidden, mut output) = ([0.0; 4], [0.0; 1]);
            let network = Mlp::new(shape, Activation::Identity, &params);
            network.forward(&input, &mut hidden, &mut output);
            (hidden[..3].to_vec(), output[0])
        };
        assert_eq!(ask([0.0, -5.0]), (vec![0.0, 0.0, 0.5], 50.0));
        assert_eq!(ask([-9.0, 1.0]), (vec![0.5, 0.0, 0.0], 0.5));
        assert_eq!(ask([9.0, 2.25]), (vec![1.0, 0.25, 1.0], 103.5));
    }

    #[test]
    fn hand_built_xor_network_works() {
        #[rustfmt::skip]
        let params = [
            1.0, 1.0,
            1.0, 1.0,
            0.0, -1.0,
            1.0, -2.0,
            0.0,
        ];
        let network = Mlp::new(Shape::new(2, 2, 1), Activation::Identity, &params);
        for (input, expected) in [
            ([0.0, 0.0], 0.0),
            ([0.0, 1.0], 1.0),
            ([1.0, 0.0], 1.0),
            ([1.0, 1.0], 0.0),
        ] {
            let (mut hidden, mut output) = ([0.0; 2], [0.0; 1]);
            network.forward(&input, &mut hidden, &mut output);
            assert_eq!(output, [expected], "{input:?}");
        }
    }

    #[test]
    fn multiple_outputs_use_their_own_rows() {
        #[rustfmt::skip]
        let params = [
            1.0,        // hidden
            0.0,
            2.0,        // output 0
            -3.0,       // output 1
            0.1, 0.2,
        ];
        let (mut hidden, mut output) = ([0.0; 1], [0.0; 2]);
        Mlp::new(Shape::new(1, 1, 2), Activation::Identity, &params).forward(
            &[1.0],
            &mut hidden,
            &mut output,
        );
        close(output[0], 2.1);
        close(output[1], -2.8);
    }

    #[test]
    fn layers_feed_each_other() {
        #[rustfmt::skip]
        let params = [
            1.0, 2.0,   // first layer, neuron 0
            -1.0, 1.0,  // first layer, neuron 1
            0.5, -3.0,  // its biases
            2.0, 5.0,   // second layer, its only neuron
            -20.0,      // its bias
            10.0, 1.0,  // output neuron and its bias
        ];
        let (mut hidden, mut output) = ([0.0; 3], [0.0; 1]);
        let network = Mlp::new(Shape::deep(2, &[2, 1], 1), Activation::Identity, &params);

        // First: 11.5 and 0, as above. Second: relu(2*11.5 - 20) = 3. Output: 10*3 + 1 = 31.
        network.forward(&[3.0, 4.0], &mut hidden, &mut output);
        assert_eq!((hidden, output), ([11.5, 0.0, 3.0], [31.0]));
    }

    #[test]
    #[should_panic(expected = "input width")]
    fn wrong_input_width_is_caught() {
        let params = [0.0; 9];
        Mlp::new(Shape::new(2, 2, 1), Activation::Identity, &params).forward(
            &[0.0; 3],
            &mut [0.0; 2],
            &mut [0.0; 1],
        );
    }
}
