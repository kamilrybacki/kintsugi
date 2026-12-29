use nemalite::domain::{Activation, Shape};

use crate::domain::{EncodedSample, TrainingSession, loss_gradient, sample_loss};
use crate::ports::{Practice, TrainError};

const BETA_1: f32 = 0.9;
const BETA_2: f32 = 0.999;
const EPSILON: f32 = 1e-8;

/// Trains a network with all neurons of a layer side by side, so that a processor can work on several at once.
/// That's about five times as fast as one neuron after the other. The order of all additions is written down
/// here, so it gives the same on every machine.
///
/// `None` if a layer is too wide for that.
pub(super) fn practise(
    session: &mut TrainingSession,
    samples: &[EncodedSample],
    batch_size: usize,
    practice: Practice,
) -> Option<Result<(), TrainError>> {
    let layers = session.weights.shape.hidden_layers();
    let practise = match layers.iter().max()? {
        0..=8 => practise_with::<8>,
        9..=16 => practise_with::<16>,
        17..=32 => practise_with::<32>,
        33..=64 => practise_with::<64>,
        _ => return None,
    };
    Some(practise(session, samples, batch_size, practice))
}

/// One value for each neuron of a layer. Where there are fewer neurons, the rest stays zero, because a neuron
/// that never says anything never learns anything.
type Row<const W: usize> = [f32; W];

/// Where every parameter is found among the rows. For each hidden layer, first what every value from below
/// means to all its neurons, then their biases. At the end what the last neurons mean to each output, and the
/// biases of the outputs.
#[derive(Clone)]
struct Layout {
    /// For each hidden layer, how many values come from below, and how many neurons it has.
    layers: Vec<(usize, usize)>,
    outputs: usize,
}

impl Layout {
    fn new(shape: Shape) -> Self {
        let layers = shape.widths().zip(shape.hidden_layers().iter().copied());
        Self {
            layers: layers.collect(),
            outputs: shape.outputs,
        }
    }

    fn rows<const W: usize>(&self) -> usize {
        let hidden = self.layers.iter().map(|(below, _)| below + 1);
        hidden.sum::<usize>() + self.outputs + self.outputs.div_ceil(W)
    }

    /// Row and column of each parameter, in the order in which the network has them.
    fn places<const W: usize>(&self) -> Vec<(usize, usize)> {
        let mut places = Vec::new();
        let mut start = 0;
        for &(below, neurons) in &self.layers {
            for neuron in 0..neurons {
                places.extend((0..below).map(|i| (start + i, neuron)));
            }
            places.extend((0..neurons).map(|neuron| (start + below, neuron)));
            start += below + 1;
        }
        let neurons = self.layers.last().map_or(0, |(_, neurons)| *neurons);
        for output in 0..self.outputs {
            places.extend((0..neurons).map(|neuron| (start + output, neuron)));
        }
        start += self.outputs;
        places.extend((0..self.outputs).map(|output| (start + output / W, output % W)));
        places
    }

    fn read<const W: usize>(&self, params: &[f32]) -> Vec<Row<W>> {
        let mut rows = vec![[0.0; W]; self.rows::<W>()];
        for ((row, column), &value) in self.places::<W>().into_iter().zip(params) {
            rows[row][column] = value;
        }
        rows
    }

    fn write<const W: usize>(&self, rows: &[Row<W>], params: &mut [f32]) {
        for ((row, column), value) in self.places::<W>().into_iter().zip(params) {
            *value = rows[row][column];
        }
    }
}

fn practise_with<const W: usize>(
    session: &mut TrainingSession,
    samples: &[EncodedSample],
    batch_size: usize,
    practice: Practice,
) -> Result<(), TrainError> {
    let layout = Layout::new(session.weights.shape);
    let activation = session.weights.activation;
    let mut params = layout.read::<W>(&session.weights.params);
    let mut first_moment = layout.read::<W>(&session.first_moment);
    let mut second_moment = layout.read::<W>(&session.second_moment);
    let mut pass = Pass::new(&layout);
    let modesty = practice.modesty / samples.len() as f32;
    let focus = practice.focus / samples.len() as f32;
    let inputs = layout.layers[0].0;
    // The loss of late, or 1 where a loss says by itself how likely the labels are.
    let mut noise = None;
    let updates = practice.updates;
    for update in 0..updates {
        // Full speed for the first half, then slower and slower.
        let left = (updates - update) as f32 / updates as f32;
        let rate = practice.learning_rate * (2.0 * left).clamp(0.02, 1.0);
        pass.gradient.fill([0.0; W]);
        let mut loss = 0.0;
        for _ in 0..batch_size {
            let sample = &samples[session.rng.below(samples.len())];
            loss += pass.learn(&params, activation, sample);
        }
        let scale = 1.0 / batch_size as f32;
        let pull = modesty * noise.unwrap_or(1.0);
        if activation == Activation::Identity {
            let loss = loss * scale;
            noise = Some(noise.map_or(loss, |noise| 0.95 * noise + 0.05 * loss));
        }

        // Not `powi`, whose result may differ between platforms.
        session.decay[0] *= BETA_1;
        session.decay[1] *= BETA_2;
        let correction = session.decay.map(|decay| 1.0 / (1.0 - decay));
        let moments = first_moment.iter_mut().zip(&mut second_moment);
        let rows = params.iter_mut().zip(&pass.gradient).zip(moments);
        for (row, ((param, gradient), (m, v))) in rows.enumerate() {
            let focus = if row < inputs { focus } else { 0.0 };
            for i in 0..W {
                let gradient = scale * gradient[i] + pull * param[i] + focus * sign(param[i]);
                m[i] = BETA_1 * m[i] + (1.0 - BETA_1) * gradient;
                v[i] = BETA_2 * v[i] + (1.0 - BETA_2) * gradient * gradient;
                let step = (m[i] * correction[0]) / ((v[i] * correction[1]).sqrt() + EPSILON);
                param[i] -= rate * step;
            }
        }
    }
    if params.iter().flatten().any(|value| !value.is_finite()) {
        return Err(TrainError::Diverged);
    }
    layout.write(&params, &mut session.weights.params);
    layout.write(&first_moment, &mut session.first_moment);
    layout.write(&second_moment, &mut session.second_moment);
    Ok(())
}

/// Room for one sample on its way through the network and back.
struct Pass<'a, const W: usize> {
    layout: &'a Layout,
    gradient: Vec<Row<W>>,
    /// What the neurons of each hidden layer say.
    neurons: Vec<Row<W>>,
    logits: Vec<f32>,
    delta: Vec<f32>,
}

impl<'a, const W: usize> Pass<'a, W> {
    fn new(layout: &'a Layout) -> Self {
        Self {
            layout,
            gradient: vec![[0.0; W]; layout.rows::<W>()],
            neurons: vec![[0.0; W]; layout.layers.len()],
            logits: vec![0.0; layout.outputs],
            delta: vec![0.0; layout.outputs],
        }
    }

    /// Adds what this sample says to the gradient. Returns its loss, but only for numbers.
    fn learn(&mut self, params: &[Row<W>], activation: Activation, sample: &EncodedSample) -> f32 {
        let Layout { layers, outputs } = self.layout;
        let mut start = 0;
        for (l, &(below, _)) in layers.iter().enumerate() {
            let (rows, bias) = params[start..=start + below].split_at(below);
            let mut neurons = bias[0];
            match l.checked_sub(1) {
                None => {
                    for (&value, row) in sample.input.iter().zip(rows) {
                        add(&mut neurons, value, row);
                    }
                }
                Some(before) => {
                    for (&value, row) in self.neurons[before].iter().zip(rows) {
                        add(&mut neurons, value, row);
                    }
                }
            }
            for neuron in &mut neurons {
                *neuron = if *neuron > 0.0 { *neuron } else { 0.0 };
            }
            self.neurons[l] = neurons;
            start += below + 1;
        }
        let last = self.neurons[layers.len() - 1];
        let (seconds, constants) = params[start..].split_at(*outputs);
        for (o, (logit, row)) in self.logits.iter_mut().zip(seconds).enumerate() {
            *logit = constants[o / W][o % W] + product(&last, row);
        }
        loss_gradient(activation, &self.logits, sample, &mut self.delta);

        let mut delta = [0.0; W];
        let (gradients, constants) = self.gradient[start..].split_at_mut(*outputs);
        let rows = gradients.iter_mut().zip(seconds);
        for (o, (&error, (gradient, row))) in self.delta.iter().zip(rows).enumerate() {
            constants[o / W][o % W] += error;
            add(gradient, error, &last);
            add(&mut delta, error, row);
        }
        for (l, &(below, _)) in layers.iter().enumerate().rev() {
            start -= below + 1;
            for (delta, neuron) in delta.iter_mut().zip(&self.neurons[l]) {
                *delta = if *neuron > 0.0 { *delta } else { 0.0 };
            }
            let (gradients, bias) = self.gradient[start..=start + below].split_at_mut(below);
            add(&mut bias[0], 1.0, &delta);
            let Some(before) = l.checked_sub(1) else {
                for (&value, gradient) in sample.input.iter().zip(gradients) {
                    add(gradient, value, &delta);
                }
                break;
            };
            let mut next = [0.0; W];
            let rows = gradients.iter_mut().zip(&params[start..start + below]);
            for ((&value, next), (gradient, row)) in
                self.neurons[before].iter().zip(&mut next).zip(rows)
            {
                // Whoever didn't say anything isn't to blame.
                if value > 0.0 {
                    add(gradient, value, &delta);
                    *next = product(&delta, row);
                }
            }
            delta = next;
        }
        match activation {
            Activation::Identity => sample_loss(activation, &self.logits, sample),
            Activation::Sigmoid => 0.0,
        }
    }
}

/// 1 or -1, and 0 for 0. A neuron that isn't there must stay that way.
#[inline(always)]
pub(super) fn sign(value: f32) -> f32 {
    let positive = if value > 0.0 { 1.0 } else { 0.0 };
    let negative = if value < 0.0 { 1.0 } else { 0.0 };
    positive - negative
}

/// `target += factor * row`
#[inline(always)]
fn add<const W: usize>(target: &mut Row<W>, factor: f32, row: &Row<W>) {
    for i in 0..W {
        target[i] += factor * row[i];
    }
}

/// Sum of all products, eight side by side and then in pairs.
#[inline(always)]
fn product<const W: usize>(a: &Row<W>, b: &Row<W>) -> f32 {
    let mut sums = [0.0; 8];
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    let [a, b, c, d, e, f, g, h] = sums;
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}
