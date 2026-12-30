use super::math::sigmoid;
use super::mlp::{cut, dot};
use crate::domain::{Activation, PIECE, Shape, WeightArtifact};
use crate::encoding::Asked;
use crate::macro_support::likeliest;

/// Neurons that are computed side by side, from the widest group to the narrowest. Fewer than the last
/// one are computed one after the other.
const GROUPS: [usize; 3] = [16, 8, 4];

/// The largest `x` for which `sigmoid(x) > 0.5` is still false.
const EVEN: f32 = 1.5 / 16_777_216.0;
/// Between minus and plus this number, whatever is larger by [`CLEARLY`] also has the larger sigmoid. Close
/// to 0 and to 1 many numbers have the same one, and then the first of them counts.
const ORDERED: f32 = 8.0;
/// See [`ORDERED`].
const CLEARLY: f32 = 0.01;

/// The same network as [`Mlp`](super::Mlp), for answering only: every number that comes out has the same
/// bits, in half of the time or less.
///
/// An [`Mlp`](super::Mlp) computes one neuron after the other, and each of them waits for its own sum. Here
/// up to 16 neurons take the next input together. That needs their weights next to each other, so
/// [`pack`] has to put them there first.
#[derive(Clone, Copy, Debug)]
pub struct Packed<'a> {
    shape: Shape,
    activation: Activation,
    params: &'a [f32],
}

impl<'a> Packed<'a> {
    /// `params` are what [`pack`] or [`WeightArtifact::packed`] returned.
    ///
    /// # Panics
    /// If `params` does not hold exactly [`Shape::param_count`] values.
    #[inline(always)]
    pub fn new(shape: Shape, activation: Activation, params: &'a [f32]) -> Self {
        assert_eq!(params.len(), shape.param_count(), "parameter count");
        Self {
            shape,
            activation,
            params,
        }
    }

    /// Runs the network, with the same scratch space as [`Mlp::forward`](super::Mlp::forward).
    ///
    /// A probability takes about as long as everything before it. So `output` only gets them if
    /// `asked` wants to know their values. Otherwise it gets a 1 for every yes and a 0 for every no.
    ///
    /// # Panics
    /// If a slice does not match the shape.
    // Always inlined, because then the sizes are known in a finished program and the loops are gone.
    #[inline(always)]
    pub fn forward(&self, asked: Asked, input: &[f32], hidden: &mut [f32], output: &mut [f32]) {
        self.logits(input, hidden, output);
        if self.activation == Activation::Identity {
            return;
        }
        let largest = (asked == Asked::Largest).then(|| clearly_largest(output));
        if asked == Asked::YesOrNo {
            output
                .iter_mut()
                .for_each(|logit| *logit = f32::from(*logit > EVEN));
        } else if let Some(Some(largest)) = largest {
            output.fill(0.0);
            output[largest] = 1.0;
        } else {
            output.iter_mut().for_each(|logit| *logit = sigmoid(*logit));
        }
    }

    #[inline(always)]
    fn logits(&self, input: &[f32], hidden: &mut [f32], output: &mut [f32]) {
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
    /// The weights in the order that [`Packed`] needs.
    pub fn packed(&self) -> Vec<f32> {
        let mut packed = vec![0.0; self.params.len()];
        pack_into(&self.shape, &self.params, &mut packed);
        packed
    }
}

/// Weights and biases of a network of this shape, in the order that [`Packed`] needs.
///
/// # Panics
/// If there aren't exactly [`Shape::param_count`] of them.
pub const fn pack<const N: usize>(shape: Shape, params: [f32; N]) -> [f32; N] {
    let mut packed = [0.0; N];
    pack_into(&shape, &params, &mut packed);
    packed
}

/// Every group gets its weights for the first input, then those for the second one, and so on. Neurons
/// without a group, biases and pieces stay where they are.
const fn pack_into(shape: &Shape, params: &[f32], packed: &mut [f32]) {
    assert!(params.len() == shape.param_count(), "parameter count");
    let hidden = shape.hidden_layers();
    let mut start = 0;
    while start < PIECE * shape.pieces {
        packed[start] = params[start];
        start += 1;
    }
    let mut inputs = shape.seen();
    let mut layer = 0;
    while layer <= hidden.len() {
        let neurons = if layer < hidden.len() {
            hidden[layer]
        } else {
            shape.outputs
        };
        let mut neuron = 0;
        while neuron < neurons {
            let group = group(neurons - neuron);
            let first = start + neuron * inputs;
            let mut i = 0;
            while i < group * inputs {
                let (input, member) = (i / group, i % group);
                packed[first + i] = params[first + member * inputs + input];
                i += 1;
            }
            neuron += group;
        }
        start += inputs * neurons;
        let end = start + neurons;
        while start < end {
            packed[start] = params[start];
            start += 1;
        }
        inputs = neurons;
        layer += 1;
    }
}

/// How many of these neurons are computed side by side first.
const fn group(neurons: usize) -> usize {
    let mut i = 0;
    while i < GROUPS.len() {
        if neurons >= GROUPS[i] {
            return GROUPS[i];
        }
        i += 1;
    }
    1
}

/// Which number has the largest sigmoid, if that can be told without computing any.
#[inline(always)]
fn clearly_largest(logits: &[f32]) -> Option<usize> {
    let largest = likeliest(logits);
    let value = logits[largest];
    let is_clear = |(i, other): (usize, &f32)| i == largest || *other < value - CLEARLY;
    (value.abs() < ORDERED && logits.iter().enumerate().all(is_clear)).then_some(largest)
}

/// Computes one layer from the parameters at the start of `params` and returns the rest of them.
#[inline(always)]
fn layer<'a>(params: &'a [f32], input: &[f32], output: &mut [f32]) -> &'a [f32] {
    let (weights, rest) = params.split_at(input.len() * output.len());
    let (biases, rest) = rest.split_at(output.len());
    let left = side_by_side::<{ GROUPS[0] }>((weights, biases, output), input);
    let left = side_by_side::<{ GROUPS[1] }>(left, input);
    let (weights, biases, output) = side_by_side::<{ GROUPS[2] }>(left, input);
    let rows = weights.chunks_exact(input.len());
    for ((value, row), bias) in output.iter_mut().zip(rows).zip(biases) {
        *value = dot(row, input) + bias;
    }
    rest
}

/// Weights and biases of the neurons that are still to be computed, and where their values go.
type Neurons<'a, 'b> = (&'a [f32], &'a [f32], &'b mut [f32]);

/// Computes as many groups of `N` neurons as there are, and returns what is left.
#[inline(always)]
fn side_by_side<'a, 'b, const N: usize>(
    (weights, biases, output): Neurons<'a, 'b>,
    input: &[f32],
) -> Neurons<'a, 'b> {
    let (groups, output) = output.as_chunks_mut::<N>();
    let (bias_groups, biases) = biases.as_chunks::<N>();
    let (weights, others) = weights.split_at(groups.len() * N * input.len());
    let weights = weights.chunks_exact(N * input.len());
    for ((values, weights), biases) in groups.iter_mut().zip(weights).zip(bias_groups) {
        *values = dots(weights, input);
        add(values, biases);
    }
    (others, biases, output)
}

/// [`dot`] for `N` neurons at once. Each of them adds in the very same order as there.
#[inline(always)]
fn dots<const N: usize>(weights: &[f32], input: &[f32]) -> [f32; N] {
    const LANES: usize = 8;

    let (columns, _) = weights.as_chunks::<N>();
    let (inputs, few) = input.as_chunks::<LANES>();
    let (many, last) = columns.split_at(input.len() - few.len());
    let (many, _) = many.as_chunks::<LANES>();

    // Sums of floats start with -0.0, the only number that changes nothing.
    let mut tail = [-0.0; N];
    for (column, value) in last.iter().zip(few) {
        add(&mut tail, &column.map(|weight| weight * value));
    }
    if inputs.is_empty() {
        // Eight empty lanes make a zero. Few inputs are the usual case, so it's worth a shortcut.
        let mut sums = [0.0; N];
        add(&mut sums, &tail);
        return sums;
    }
    let mut sums = [-0.0; N];
    for lane in 0..LANES {
        let mut sum = [0.0; N];
        for (columns, values) in many.iter().zip(inputs) {
            add(&mut sum, &columns[lane].map(|weight| weight * values[lane]));
        }
        add(&mut sums, &sum);
    }
    add(&mut sums, &tail);
    sums
}

#[inline(always)]
fn add<const N: usize>(sums: &mut [f32; N], values: &[f32; N]) {
    for (sum, value) in sums.iter_mut().zip(values) {
        *sum += value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::Mlp;

    /// Numbers that look random, from the most ordinary ones to those that are hard to add up.
    fn numbers(seed: u32) -> impl Iterator<Item = f32> {
        let mut state = seed;
        std::iter::repeat_with(move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = (state >> 8) as f32 / 8_388_608.0 - 1.0;
            match state >> 28 {
                0 => 0.0,
                1 => -0.0,
                2 => value * 1e20,
                3 => value * 1e-20,
                _ => value,
            }
        })
    }

    #[test]
    fn answers_have_the_same_bits() {
        let mut shapes = vec![
            Shape::deep(6, &[32, 32], 3),
            Shape::deep(3, &[17, 5, 29], 2),
        ];
        for inputs in [1, 2, 7, 8, 9, 16, 34] {
            shapes.extend((1..=33).map(|neurons| Shape::new(inputs, neurons, 1)));
            shapes.push(Shape::new(inputs, 16, 21));
            shapes.push(Shape::deep(inputs, &[16, 9], 2).with_pieces(3 * inputs + 1));
        }
        for shape in shapes {
            let mut weights = WeightArtifact {
                spec: crate::SpecHash::from_raw(0),
                schema: 0,
                shape,
                activation: Activation::Sigmoid,
                params: numbers(7).take(shape.param_count()).collect(),
            };
            for (piece, which) in weights.params[..shape.pieces].iter_mut().enumerate() {
                *which = (piece % shape.inputs) as f32;
            }
            let params = weights.packed();
            let packed = Packed::new(shape, Activation::Sigmoid, &params);
            let mut values = numbers(8);
            for _ in 0..50 {
                let input: Vec<_> = values.by_ref().take(shape.inputs).collect();
                let run = |network: &dyn Fn(&mut [f32], &mut [f32])| {
                    let mut hidden = vec![0.0; shape.hidden];
                    let mut output = vec![0.0; shape.outputs];
                    network(&mut hidden, &mut output);
                    (hidden.into_iter().chain(output))
                        .map(f32::to_bits)
                        .collect::<Vec<_>>()
                };
                let expected = run(&|hidden, output| {
                    Mlp::new(shape, Activation::Sigmoid, &weights.params)
                        .forward(&input, hidden, output);
                });
                let ask =
                    |asked| run(&|hidden, output| packed.forward(asked, &input, hidden, output));
                assert_eq!(ask(Asked::Values), expected, "{shape} of {input:?}");

                let output = |bits: &[u32]| -> Vec<f32> {
                    bits[shape.hidden..]
                        .iter()
                        .copied()
                        .map(f32::from_bits)
                        .collect()
                };
                let above =
                    |bits: &[u32]| output(bits).iter().map(|&p| p > 0.5).collect::<Vec<_>>();
                assert_eq!(
                    above(&ask(Asked::YesOrNo)),
                    above(&expected),
                    "{shape} of {input:?}"
                );
                assert_eq!(
                    likeliest(&output(&ask(Asked::Largest))),
                    likeliest(&output(&expected)),
                    "{shape} of {input:?}"
                );
            }
        }
    }

    #[test]
    fn a_probability_is_above_one_half_from_the_same_number_on() {
        assert!(sigmoid(EVEN) <= 0.5 && sigmoid(EVEN.next_up()) > 0.5);
        // Everything close to it. What is further away was compared once, which takes a minute.
        let close = (1.0_f32 / (1 << 25) as f32).to_bits()..(1.0_f32 / (1 << 22) as f32).to_bits();
        for value in close.map(f32::from_bits) {
            assert_eq!(sigmoid(value) > 0.5, value > EVEN, "{value:e}");
            assert!(sigmoid(-value) <= 0.5, "-{value:e}");
        }
        for value in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
        ] {
            assert_eq!(sigmoid(value) > 0.5, value > EVEN, "{value}");
        }
    }

    #[test]
    fn what_is_clearly_larger_has_the_larger_probability() {
        // Close to both ends, where neighbours look alike, and in between.
        for step in -8_000..8_000 {
            let value = step as f32 / 1_000.0;
            let logits = [value - 1.01 * CLEARLY, value, f32::NEG_INFINITY];
            assert_eq!(
                clearly_largest(&logits),
                (value.abs() < ORDERED).then_some(1)
            );
            assert!(sigmoid(logits[0]) < sigmoid(value), "{value}");
        }
        for unclear in [
            [1.0, 1.0],
            [1.0, 1.0 + CLEARLY / 2.0],
            [30.0, 20.0],
            [-90.0, -100.0],
            [f32::NAN, 1.0],
        ] {
            assert_eq!(clearly_largest(&unclear), None, "{unclear:?}");
        }
    }

    #[test]
    fn weights_can_be_packed_when_compiling() {
        const SHAPE: Shape = Shape::new(2, 5, 1);
        const N: usize = SHAPE.param_count();
        static PACKED: [f32; N] = pack(SHAPE, {
            let (mut params, mut i) = ([0.0; N], 0);
            while i < N {
                params[i] = i as f32;
                i += 1;
            }
            params
        });
        // Four neurons side by side, one alone, five biases, and the output layer.
        let expected = [
            0.0, 2.0, 4.0, 6.0, 1.0, 3.0, 5.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0, 17.0, 18.0, 19.0, 20.0,
        ];
        assert_eq!(PACKED, expected);
    }
}
