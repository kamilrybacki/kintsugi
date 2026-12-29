use nemalite::WeightArtifact;
use nemalite::domain::Shape;

use super::{EncodedSample, Rng};

/// A network taken apart into its layers, so that it can change shape without forgetting what it
/// has learned.
///
/// Right after such a change it answers as before, or nearly so. What it makes of the new neurons is
/// up to the training that follows.
#[derive(Clone, Debug, PartialEq)]
pub struct Layers {
    /// Everything but the shape and the parameters.
    template: WeightArtifact,
    /// From the first hidden layer to the output.
    layers: Vec<Layer>,
}

#[derive(Clone, Debug, PartialEq)]
struct Layer {
    /// One row of weights per neuron.
    rows: Vec<Vec<f32>>,
    biases: Vec<f32>,
}

impl From<&WeightArtifact> for Layers {
    fn from(weights: &WeightArtifact) -> Self {
        let mut params = weights.params.as_slice();
        let widths = weights.shape.widths();
        let layers = (widths.clone().zip(widths.skip(1)))
            .map(|(inputs, neurons)| {
                let (rows, rest) = params.split_at(inputs * neurons);
                let (biases, rest) = rest.split_at(neurons);
                params = rest;
                Layer {
                    rows: rows.chunks_exact(inputs).map(<[f32]>::to_vec).collect(),
                    biases: biases.to_vec(),
                }
            })
            .collect();
        let template = WeightArtifact {
            params: Vec::new(),
            ..*weights
        };
        Self { template, layers }
    }
}

impl From<Layers> for WeightArtifact {
    fn from(network: Layers) -> Self {
        let Shape {
            inputs, outputs, ..
        } = network.template.shape;
        let shape = Shape::deep(inputs, &network.widths(), outputs);
        let params = (network.layers.into_iter())
            .flat_map(|layer| layer.rows.into_iter().flatten().chain(layer.biases))
            .collect();
        Self {
            shape,
            params,
            ..network.template
        }
    }
}

impl Layers {
    /// Neurons in each hidden layer.
    pub fn widths(&self) -> Vec<usize> {
        let hidden = &self.layers[..self.depth()];
        hidden.iter().map(|layer| layer.rows.len()).collect()
    }

    /// Number of hidden layers.
    pub fn depth(&self) -> usize {
        self.layers.len() - 1
    }

    /// Adds a neuron that nobody listens to yet.
    ///
    /// With an `input`, the neuron is about to fire for it: that is where the answers of the network
    /// can start to differ from what they were.
    pub fn add_neuron(&mut self, layer: usize, input: Option<&[f32]>, rng: &mut Rng) {
        let inputs = self.layers[layer].rows[0].len();
        let limit = (6.0 / inputs as f32).sqrt();
        let row: Vec<f32> = (0..inputs).map(|_| rng.between(-limit, limit)).collect();
        let bias = input.map_or(0.0, |input| {
            let values = self.values(input, layer);
            0.1 * limit - dot(&row, &values)
        });
        self.layers[layer].rows.push(row);
        self.layers[layer].biases.push(bias);
        for listener in &mut self.layers[layer + 1].rows {
            listener.push(0.0);
        }
    }

    /// Splits a neuron into two that share its work and are slightly different, so that they can
    /// drift apart.
    pub fn split_neuron(&mut self, layer: usize, neuron: usize, rng: &mut Rng) {
        let Layer { rows, biases } = &mut self.layers[layer];
        let mut row = rows[neuron].clone();
        let size = row.iter().map(|weight| weight.abs()).sum::<f32>() / row.len() as f32;
        for weight in &mut row {
            *weight += rng.between(-0.2, 0.2) * size;
        }
        rows.push(row);
        biases.push(biases[neuron]);
        for listener in &mut self.layers[layer + 1].rows {
            listener[neuron] *= 0.5;
            listener.push(listener[neuron]);
        }
    }

    /// Takes a neuron out. Whoever listened to it takes `usual`, its usual value, for granted.
    pub fn remove_neuron(&mut self, layer: usize, neuron: usize, usual: f32) {
        self.layers[layer].rows.remove(neuron);
        self.layers[layer].biases.remove(neuron);
        let Layer { rows, biases } = &mut self.layers[layer + 1];
        for (listener, bias) in rows.iter_mut().zip(biases) {
            *bias += listener.remove(neuron) * usual;
        }
    }

    /// The neuron that would be missed the least, and its usual value.
    ///
    /// That is one whose value hardly ever changes, or one that hardly anybody listens to.
    pub fn quietest(&self, layer: usize, samples: &[EncodedSample]) -> (usize, f32) {
        let neurons = self.layers[layer].rows.len();
        let (mut sums, mut squares) = (vec![0.0_f64; neurons], vec![0.0_f64; neurons]);
        for sample in samples {
            for (neuron, value) in self.values(&sample.input, layer + 1).iter().enumerate() {
                let value = f64::from(*value);
                sums[neuron] += value;
                squares[neuron] += value * value;
            }
        }
        let count = samples.len().max(1) as f64;
        let mut quietest = (0, 0.0, f64::INFINITY);
        for neuron in 0..neurons {
            let usual = sums[neuron] / count;
            let spread = (squares[neuron] / count - usual * usual).max(0.0).sqrt();
            let listeners = &self.layers[layer + 1].rows;
            let heard: f64 = (listeners.iter())
                .map(|listener| f64::from(listener[neuron].abs()))
                .sum();
            if spread * heard < quietest.2 {
                quietest = (neuron, usual as f32, spread * heard);
            }
        }
        (quietest.0, quietest.1)
    }

    /// Adds a hidden layer behind another one that passes on what it gets.
    pub fn add_layer(&mut self, after: usize) {
        let neurons = self.layers[after].rows.len();
        let copy = |neuron| (0..neurons).map(move |from| f32::from(u8::from(from == neuron)));
        let layer = Layer {
            rows: (0..neurons).map(|neuron| copy(neuron).collect()).collect(),
            biases: vec![0.0; neurons],
        };
        self.layers.insert(after + 1, layer);
    }

    /// Puts another network next to this one. Together they answer with the average of what each of
    /// them would have said, before the activation function of the output.
    pub fn join(&mut self, mut other: Self) {
        while self.depth() < other.depth() {
            self.add_layer(self.depth() - 1);
        }
        while other.depth() < self.depth() {
            other.add_layer(other.depth() - 1);
        }
        let output = self.depth();
        for (at, (own, other)) in self.layers.iter_mut().zip(other.layers).enumerate() {
            let (inputs, more_inputs) = (own.rows[0].len(), other.rows[0].len());
            if at == output {
                for (row, more) in own.rows.iter_mut().zip(other.rows) {
                    row.extend(more);
                    row.iter_mut().for_each(|weight| *weight *= 0.5);
                }
                for (bias, more) in own.biases.iter_mut().zip(other.biases) {
                    *bias = 0.5 * (*bias + more);
                }
                continue;
            }
            // Both see the whole input of the network, but not each other.
            let blind = |inputs| std::iter::repeat_n(0.0, if at == 0 { 0 } else { inputs });
            for row in &mut own.rows {
                row.extend(blind(more_inputs));
            }
            let rows = other.rows.into_iter();
            own.rows
                .extend(rows.map(|row| blind(inputs).chain(row).collect::<Vec<_>>()));
            own.biases.extend(other.biases);
        }
    }

    /// What hidden layer `layer` gets to see for an input of the network.
    fn values(&self, input: &[f32], layer: usize) -> Vec<f32> {
        let mut values = input.to_vec();
        for Layer { rows, biases } in &self.layers[..layer] {
            values = (rows.iter().zip(biases))
                .map(|(row, bias)| (dot(row, &values) + bias).max(0.0))
                .collect();
        }
        values
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::SAMPLE_SPEC;

    fn network(hidden: &[usize], seed: u64) -> WeightArtifact {
        let mut rng = Rng::seeded(seed);
        let shape = Shape::deep(2, hidden, 1);
        let mut weights = WeightArtifact::zeroed_in(&SAMPLE_SPEC, shape);
        weights.params.fill_with(|| rng.between(-1.0, 1.0));
        weights
    }

    fn answer(weights: &WeightArtifact, input: &[f32]) -> f32 {
        let (mut hidden, mut logits) = (vec![0.0; weights.shape.hidden], [0.0]);
        (weights.network()).logits(input, &mut hidden, &mut logits);
        logits[0]
    }

    fn inputs() -> Vec<EncodedSample> {
        let mut rng = Rng::seeded(9);
        let mut sample = || EncodedSample {
            input: vec![rng.between(-1.0, 1.0), rng.between(-1.0, 1.0)],
            target: vec![0.0],
            stakes: vec![],
        };
        (0..200).map(|_| sample()).collect()
    }

    /// Changes a network and returns the largest change in its answers.
    fn difference(before: &WeightArtifact, change: impl FnOnce(&mut Layers)) -> (Shape, f32) {
        let mut layers = Layers::from(before);
        change(&mut layers);
        let after = WeightArtifact::from(layers);
        assert_eq!(after.params.len(), after.shape.param_count());
        let changes = (inputs().iter())
            .map(|sample| (answer(before, &sample.input) - answer(&after, &sample.input)).abs())
            .fold(0.0, f32::max);
        (after.shape, changes)
    }

    #[test]
    fn taking_a_network_apart_loses_nothing() {
        for hidden in [&[5][..], &[3, 4], &[2, 1, 3]] {
            let weights = network(hidden, 1);
            assert_eq!(WeightArtifact::from(Layers::from(&weights)), weights);
        }
    }

    #[test]
    fn new_neurons_and_layers_change_nothing_at_first() {
        for seed in 0..20 {
            let mut rng = Rng::seeded(seed);
            let weights = network(&[3, 2], seed);
            for layer in 0..2 {
                let input = [0.3, -0.2];
                let grow = |layers: &mut Layers| layers.add_neuron(layer, Some(&input), &mut rng);
                let (shape, change) = difference(&weights, grow);
                assert_eq!(shape.hidden, 6);
                assert_eq!(change, 0.0);
            }
            let (shape, change) = difference(&weights, |layers| layers.add_layer(0));
            assert_eq!((shape.hidden_layers(), change), (&[3, 3, 2][..], 0.0));
        }
    }

    #[test]
    fn a_new_neuron_is_about_to_fire_where_it_is_needed() {
        let input = [0.3, -0.2];
        for (layer, seed) in [(0, 1), (1, 2), (1, 3)] {
            let mut layers = Layers::from(&network(&[3, 2], seed));
            layers.add_neuron(layer, Some(&input), &mut Rng::seeded(seed));
            let value = *layers.values(&input, layer + 1).last().unwrap();
            assert!(value > 0.0 && value < 0.5, "{value}");
        }
    }

    #[test]
    fn a_split_neuron_changes_little() {
        for seed in 0..20 {
            let weights = network(&[4], seed);
            let split = |layers: &mut Layers| layers.split_neuron(0, 1, &mut Rng::seeded(seed));
            let (shape, change) = difference(&weights, split);
            assert_eq!(shape.hidden_layers(), [5]);
            assert!(change > 0.0 && change < 0.2, "{change}");
        }
    }

    #[test]
    fn joined_networks_answer_with_their_average() {
        for (one, other) in [(&[3][..], &[2][..]), (&[2, 3], &[4]), (&[2], &[1, 3, 2])] {
            let (one, other) = (network(one, 1), network(other, 2));
            let mut layers = Layers::from(&one);
            layers.join(Layers::from(&other));
            let both = WeightArtifact::from(layers);
            for sample in inputs() {
                let input = &sample.input;
                let average = 0.5 * (answer(&one, input) + answer(&other, input));
                assert!((answer(&both, input) - average).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn neurons_without_a_say_go_first_and_are_not_missed() {
        let samples = inputs();
        let mut layers = Layers::from(&network(&[3, 3], 8));
        // One that nobody hears and one that always says the same.
        layers.add_neuron(0, None, &mut Rng::seeded(1));
        assert_eq!(layers.quietest(0, &samples).0, 3);
        layers.layers[1].rows[1].fill(0.0);
        layers.layers[1].biases[1] = 0.7;
        assert_eq!(layers.quietest(1, &samples), (1, 0.7));

        let before = WeightArtifact::from(layers);
        let (shape, change) = difference(&before, |layers| {
            layers.remove_neuron(0, 3, layers.quietest(0, &samples).1);
            layers.remove_neuron(1, 1, layers.quietest(1, &samples).1);
        });
        assert_eq!(shape.hidden_layers(), [3, 2]);
        assert!(change < 1e-6, "{change}");
    }
}
