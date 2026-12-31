use nemalite::domain::{FeatureKind, Shape};
use nemalite::{FunctionSpec, WeightArtifact};

use super::{EncodedSample, Pieces, Region, Rng};

/// How far outside its region a guard still has something to say, as a share of what the samples span:
/// half of the distance to the closest one, but at least and at most this much.
const EDGE: (f32, f32) = (1e-4, 0.01);

/// A network taken apart into its layers, so that it can change shape without forgetting what it
/// has learned.
///
/// Right after such a change it answers as before, or nearly so. What it makes of the new neurons is
/// up to the training that follows.
#[derive(Clone, Debug, PartialEq)]
pub struct Layers {
    /// Everything but the shape and the parameters.
    template: WeightArtifact,
    /// Whatever happens to the layers, these stay.
    pieces: Option<Pieces>,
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
        if let Some((pieces, network)) = Pieces::split_off(weights) {
            return Self {
                pieces: Some(pieces),
                ..Self::from(&network)
            };
        }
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
        Self {
            template,
            pieces: None,
            layers,
        }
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
        let weights = Self {
            shape,
            params,
            ..network.template
        };
        match network.pieces {
            Some(pieces) => pieces.put_before(&weights),
            None => weights,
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
    ///
    /// # Panics
    /// If they don't see the same: their inputs have to be cut into the same pieces, or none of them.
    pub fn join(&mut self, mut other: Self) {
        assert_eq!(self.pieces, other.pieces, "both have to see the same");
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

    /// Adds a neuron that watches a region: it's exactly 1 for every input there, and 0 for those that
    /// are clearly outside, going by where the inputs of the samples lie. Nobody listens to it yet.
    ///
    /// Every condition gets a piece that says how far an input is from meeting it, from 0 to 1. The
    /// neuron is what is left of 1 without all of them, and the layers behind it pass that on.
    ///
    /// Returns its position in the last hidden layer. `None` if an input has neither pieces nor a range.
    pub fn add_guard(
        &mut self,
        spec: &FunctionSpec,
        region: &Region,
        samples: &[EncodedSample],
    ) -> Option<usize> {
        if self.pieces.is_none() {
            self.cut_nothing(spec)?;
        }
        let pieces = self.pieces.as_mut()?;
        let before = pieces.len();
        for (input, feature) in spec.inputs.iter().enumerate() {
            let (low, high) = (region.low[input], region.high[input]);
            let (lowest, highest) = match feature.kind {
                FeatureKind::Flag => (0.0, 1.0),
                FeatureKind::Range { .. } => (-1.0, 1.0),
                FeatureKind::Real => (f32::NEG_INFINITY, f32::INFINITY),
            };
            let is_flag = feature.kind == FeatureKind::Flag;
            let distance = |outside: fn(f32, f32) -> f32, limit: f32| {
                if is_flag {
                    return 1.0;
                }
                let values = || samples.iter().map(|one| one.input[input]);
                let (from, to) = values().fold((limit, limit), |(from, to), value| {
                    (from.min(value), to.max(value))
                });
                let gaps = values().map(|value| outside(limit, value));
                let gap = gaps.filter(|gap| *gap > 0.0).fold(f32::INFINITY, f32::min);
                let (least, most) = EDGE;
                let span = (to - from).max(1e-3);
                (0.5 * gap).clamp(least * span, most * span)
            };
            if low > lowest {
                let distance = distance(|limit, value| limit - value, low);
                pieces.add_edge(input, low, -distance);
            }
            if high < highest {
                let distance = distance(|limit, value| value - limit, high);
                pieces.add_edge(input, high, distance);
            }
        }
        let conditions = pieces.len() - before;
        for row in &mut self.layers[0].rows {
            row.resize(before + conditions, 0.0);
        }
        let mut guard = vec![0.0; before];
        guard.resize(before + conditions, -1.0);
        self.layers[0].rows.push(guard);
        self.layers[0].biases.push(1.0);
        let (_, above) = self.layers.split_first_mut()?;
        let (output, hidden) = above.split_last_mut()?;
        for Layer { rows, biases } in hidden {
            rows.iter_mut().for_each(|listener| listener.push(0.0));
            let mut passes_on = vec![0.0; rows[0].len()];
            *passes_on.last_mut()? = 1.0;
            rows.push(passes_on);
            biases.push(0.0);
        }
        output
            .rows
            .iter_mut()
            .for_each(|listener| listener.push(0.0));
        Some(self.layers[self.depth() - 1].rows.len() - 1)
    }

    /// Lets an output listen to a neuron of the last hidden layer more than before.
    pub fn listen_more(&mut self, output: usize, neuron: usize, by: f32) {
        let depth = self.depth();
        self.layers[depth].rows[output][neuron] += by;
    }

    /// Puts pieces in front of a network that it can't tell from its inputs. `None` if one of them has no
    /// range.
    fn cut_nothing(&mut self, spec: &FunctionSpec) -> Option<()> {
        let pieces = Pieces::whole(spec)?;
        let Layer { rows, biases } = &mut self.layers[0];
        for (row, bias) in rows.iter_mut().zip(biases) {
            for (weight, (begin, length)) in row.iter_mut().zip(pieces.extents()) {
                *bias += *weight * begin;
                *weight *= length;
            }
        }
        self.pieces = Some(pieces);
        Some(())
    }

    /// What hidden layer `layer` gets to see for an input of the network.
    fn values(&self, input: &[f32], layer: usize) -> Vec<f32> {
        let mut values = match &self.pieces {
            Some(pieces) => pieces.cut(input),
            None => input.to_vec(),
        };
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
            origin: 0,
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
            let weights = behind_pieces(hidden, 1);
            assert_eq!(WeightArtifact::from(Layers::from(&weights)), weights);
        }
    }

    /// Both inputs cut in two.
    fn behind_pieces(hidden: &[usize], seed: u64) -> WeightArtifact {
        let mut rng = Rng::seeded(seed);
        let shape = Shape::deep(2, hidden, 1).with_pieces(4);
        let mut weights = WeightArtifact::zeroed_in(&SAMPLE_SPEC, shape);
        weights.params.fill_with(|| rng.between(-1.0, 1.0));
        let cuts = [
            0.0, 0.0, 1.0, 1.0, -1.0, 0.2, -1.0, -0.1, 1.0, 1.25, 1.1, 0.9,
        ];
        weights.params[..cuts.len()].copy_from_slice(&cuts);
        weights
    }

    #[test]
    fn pieces_stay_whatever_happens_behind_them() {
        let mut rng = Rng::seeded(3);
        let weights = behind_pieces(&[3, 2], 5);
        let grow = |layers: &mut Layers| {
            layers.add_neuron(0, Some(&[0.3, -0.2]), &mut rng);
            layers.add_layer(1);
        };
        let (shape, change) = difference(&weights, grow);
        assert_eq!(shape.to_string(), "2 → 4 pieces → 4 → 2 → 2 → 1");
        assert_eq!(change, 0.0);
    }

    #[test]
    fn a_guard_knows_exactly_where_its_region_is() {
        use nemalite::law::{Law, at_least, at_most, is, is_not};

        let samples = inputs();
        let laws = [
            Law::when(at_least("load", 7.3)).and(is_not("idle")),
            Law::when(at_least("load", 2.0)).and(at_most("load", 4.7)),
            Law::when(is("idle")),
        ];
        for (seed, conditions) in (0..).zip(laws) {
            let region = Region::of(&SAMPLE_SPEC, &conditions.returns(true).into()).unwrap();
            for before in [
                network(&[3], seed),
                network(&[3, 2], seed),
                behind_pieces(&[3, 4], seed),
            ] {
                let mut layers = Layers::from(&before);
                let guard = layers.add_guard(&SAMPLE_SPEC, &region, &samples).unwrap();
                let silent = WeightArtifact::from(layers.clone());
                layers.listen_more(0, guard, 100.0);
                let after = WeightArtifact::from(layers);
                for step in -1000..=1000 {
                    for idle in [0.0, 1.0] {
                        let input = [step as f32 / 1000.0, idle];
                        let own = answer(&before, &input);
                        assert!((answer(&silent, &input) - own).abs() < 1e-5);
                        let gain = answer(&after, &input) - own;
                        if region.contains(&input) {
                            assert!((gain - 100.0).abs() < 1e-4, "{gain} at {input:?}");
                        }
                    }
                }
                // Samples outside aren't touched.
                let outside = samples.iter().filter(|one| !region.contains(&one.input));
                for EncodedSample { input, .. } in outside.filter(|one| one.input[1] <= 0.0) {
                    let input = [input[0], 0.0];
                    if !region.contains(&input) {
                        assert!((answer(&after, &input) - answer(&before, &input)).abs() < 1e-4);
                    }
                }
            }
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
