//! Backpropagation for all samples of a batch and eight neurons at the same time. That takes about half as long
//! as one after the other.
//!
//! Floats give another sum in another order, so every order is written down here. What comes out is the same
//! on every machine, no matter how many numbers its processor takes at once.

use nemalite::domain::{Activation, Shape};
use nemalite::inference::{exp_eight, ln_1p, sigmoids};

use crate::domain::{EncodedSample, Stake, TrainingSession};
use crate::ports::TrainError;

const BETA_1: f32 = 0.9;
const BETA_2: f32 = 0.999;
const EPSILON: f32 = 1e-8;

/// The same thing about eight neurons. Where there are fewer, the rest stays zero, because a neuron that never
/// says anything never learns anything.
type Eight = [f32; 8];

/// So many sums grow side by side. A processor starts the next addition before the last one is done, if they
/// aren't about the same number. Whatever is summed up comes in multiples of that, with zeros at the end.
const SUMS: usize = 4;

/// In which order numbers are added up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Order {
    /// Like [`dot`](nemalite::inference::dot) does it, and errors travel down from one output after the other.
    /// That's how networks of a fixed size have always been trained, down to the last bit.
    OutputByOutput,
    /// The same, but the errors of all outputs travel together. For networks that find out their size.
    OutputsTogether,
    /// Whatever is fastest. For networks that learn from facts.
    Fastest,
}

/// How to change the weights after a batch.
#[derive(Clone, Copy, Debug)]
pub(super) struct Update {
    pub(super) learning_rate: f32,
    /// How much each weight wants to be zero, next to what the samples want.
    pub(super) pull: f32,
    /// The same for the weights of the inputs, however small they are already.
    pub(super) focus: f32,
}

/// Where a hidden layer finds its parameters. Each group of eight neurons has a row for every value from
/// below, and one for the biases.
#[derive(Clone, Copy, Debug)]
struct Layer {
    below: usize,
    neurons: usize,
    start: usize,
}

impl Layer {
    fn groups(self) -> usize {
        self.neurons.div_ceil(8)
    }

    /// Rows of each group.
    fn length(self) -> usize {
        (self.below + 1).next_multiple_of(SUMS)
    }

    fn rows(self) -> std::ops::Range<usize> {
        self.start..self.start + self.groups() * self.length()
    }

    /// Numbers that hold what the neurons say about a sample. There is room for a one behind them, which goes
    /// with the biases of the layer above.
    fn stride(self) -> usize {
        (self.neurons + 1).next_multiple_of(8)
    }
}

/// Where everything is. The outputs come last: each group of eight neurons below them has a row per output, and
/// then there are the biases.
#[derive(Clone, Debug)]
struct Layout {
    layers: Vec<Layer>,
    last: Layer,
    outputs: usize,
    biases_at: usize,
}

impl Layout {
    fn new(shape: Shape) -> Self {
        let (mut layers, mut start) = (Vec::new(), 0);
        for (below, &neurons) in shape.widths().zip(shape.hidden_layers()) {
            let layer = Layer {
                below,
                neurons,
                start,
            };
            start = layer.rows().end;
            layers.push(layer);
        }
        let last = *layers.last().expect("a network has a hidden layer");
        Self {
            layers,
            last,
            outputs: shape.outputs,
            biases_at: start + last.groups() * shape.outputs,
        }
    }

    fn rows(&self) -> usize {
        self.biases_at + self.outputs.div_ceil(8)
    }

    /// Row and column of each parameter, in the order in which a network has them.
    fn places(&self) -> Vec<(usize, usize)> {
        let mut places = Vec::new();
        for layer in &self.layers {
            let place = |neuron: usize, i: usize| {
                (layer.start + neuron / 8 * layer.length() + i, neuron % 8)
            };
            for neuron in 0..layer.neurons {
                places.extend((0..layer.below).map(|i| place(neuron, i)));
            }
            places.extend((0..layer.neurons).map(|neuron| place(neuron, layer.below)));
        }
        let start = self.last.rows().end;
        for output in 0..self.outputs {
            let row = |neuron| start + neuron / 8 * self.outputs + output;
            places.extend((0..self.last.neurons).map(|neuron| (row(neuron), neuron % 8)));
        }
        places.extend((0..self.outputs).map(|output| (self.biases_at + output / 8, output % 8)));
        places
    }

    fn read(&self, params: &[f32]) -> Vec<Eight> {
        let mut rows = vec![[0.0; 8]; self.rows()];
        for ((row, column), &value) in self.places().into_iter().zip(params) {
            rows[row][column] = value;
        }
        rows
    }

    fn write(&self, rows: &[Eight], params: &mut [f32]) {
        for ((row, column), value) in self.places().into_iter().zip(params) {
            *value = rows[row][column];
        }
    }
}

/// All samples in a row, so that nobody has to look for them. Each has its inputs, a one that goes with the
/// biases, its targets, and for each of them a weight and a lean, see [`Stake`].
struct Lessons {
    records: Vec<f32>,
    /// Numbers per sample, and how many of them come before the targets.
    length: usize,
    inputs: usize,
}

impl Lessons {
    fn new<'a>(layout: &Layout, samples: impl Iterator<Item = &'a EncodedSample>) -> Self {
        let inputs = layout.layers[0].length();
        let mut records = Vec::new();
        for (i, sample) in samples.enumerate() {
            records.extend(sample.input.iter().chain(&[1.0]));
            records.resize(i * (inputs + 3 * layout.outputs) + inputs, 0.0);
            records.extend(&sample.target);
            let stake = |output| {
                let ordinary = Stake {
                    weight: 1.0,
                    lean: 0.0,
                };
                sample.stakes.get(output).copied().unwrap_or(ordinary)
            };
            records.extend((0..layout.outputs).map(|output| stake(output).weight));
            records.extend((0..layout.outputs).map(|output| stake(output).lean));
        }
        Self {
            records,
            length: inputs + 3 * layout.outputs,
            inputs,
        }
    }

    /// Targets, weights and leans of the sample that starts there.
    #[inline(always)]
    fn asked(&self, start: usize, outputs: usize) -> [&[f32]; 3] {
        let asked = &self.records[start + self.inputs..][..3 * outputs];
        let (targets, stakes) = asked.split_at(outputs);
        let (weights, leans) = stakes.split_at(outputs);
        [targets, weights, leans]
    }
}

/// A network in training.
pub(super) struct Workout {
    order: Order,
    activation: Activation,
    layout: Layout,
    lessons: Lessons,
    params: Vec<Eight>,
    first_moment: Vec<Eight>,
    second_moment: Vec<Eight>,
    gradient: Vec<Eight>,
    /// For each parameter a one if it's a weight of the inputs, and a zero otherwise.
    of_inputs: Vec<f32>,
    /// Where the samples of the batch start among the lessons.
    batch: Vec<usize>,
    /// What each hidden layer says: for each group of eight neurons a row per sample.
    said: Vec<Vec<Eight>>,
    /// The same, one sample after the other. The highest hidden layer doesn't need it.
    values: Vec<Vec<f32>>,
    /// For each output of each sample first the logit, then what's wrong with it.
    outputs: Vec<f32>,
    losses: Vec<f32>,
    /// What's wrong with what the layer at hand says: for each group of eight neurons a row per error. There is
    /// one error per sample, or one per output of each sample if they travel one by one.
    blame: Vec<Eight>,
    /// The same, one error after the other.
    blamed: Vec<f32>,
    /// Where the values from below start, for each error.
    sources: Vec<usize>,
    /// The weights of a layer with a row for each of its neurons.
    turned: Vec<Eight>,
}

impl Workout {
    pub(super) fn new<'a>(
        session: &TrainingSession,
        samples: impl Iterator<Item = &'a EncodedSample>,
        order: Order,
    ) -> Self {
        let layout = Layout::new(session.weights.shape);
        let first = layout.layers[0];
        let of_inputs = |row| first.rows().contains(&row) && row % first.length() < first.below;
        Self {
            order,
            activation: session.weights.activation,
            lessons: Lessons::new(&layout, samples),
            params: layout.read(&session.weights.params),
            first_moment: layout.read(&session.first_moment),
            second_moment: layout.read(&session.second_moment),
            gradient: vec![[0.0; 8]; layout.rows()],
            of_inputs: (0..8 * layout.rows())
                .map(|i| f32::from(of_inputs(i / 8)))
                .collect(),
            batch: Vec::new(),
            said: vec![Vec::new(); layout.layers.len()],
            values: vec![Vec::new(); layout.layers.len()],
            outputs: Vec::new(),
            losses: Vec::new(),
            blame: Vec::new(),
            blamed: Vec::new(),
            sources: Vec::new(),
            turned: Vec::new(),
            layout,
        }
    }

    /// Hands over what was learned.
    pub(super) fn finish(&self, session: &mut TrainingSession) {
        let layout = &self.layout;
        layout.write(&self.params, &mut session.weights.params);
        layout.write(&self.first_moment, &mut session.first_moment);
        layout.write(&self.second_moment, &mut session.second_moment);
    }

    /// Mean gradient of the last batch, which had so many samples.
    #[cfg(test)]
    pub(super) fn gradient(&self, samples: usize) -> Vec<f32> {
        let mut gradient = vec![0.0; self.layout.places().len()];
        self.layout.write(&self.gradient, &mut gradient);
        let scale = match self.order {
            Order::Fastest => 1.0 / samples as f32,
            Order::OutputByOutput | Order::OutputsTogether => 1.0,
        };
        gradient.iter().map(|sum| scale * sum).collect()
    }

    /// One Adam update on the samples at the given indices. Returns their mean loss, or zero if nobody needs
    /// it. If there is an error, nothing changes.
    pub(super) fn update(
        &mut self,
        decay: &mut [f32; 2],
        batch: &[usize],
        update: Update,
    ) -> Result<f32, TrainError> {
        match self.order {
            Order::Fastest => self.update_with::<true>(decay, batch, update),
            Order::OutputByOutput | Order::OutputsTogether => {
                self.update_with::<false>(decay, batch, update)
            }
        }
    }

    fn update_with<const FASTEST: bool>(
        &mut self,
        decay: &mut [f32; 2],
        batch: &[usize],
        update: Update,
    ) -> Result<f32, TrainError> {
        let scale = 1.0 / batch.len() as f32;
        let length = self.lessons.length;
        self.batch.clear();
        self.batch
            .extend(batch.iter().map(|sample| sample * length));
        // Nobody asks what is wrong with those at the end.
        let count = batch.len().next_multiple_of(SUMS);
        self.batch.resize(count, 0);

        self.listen::<FASTEST>();
        // Most functions have a single output, and it's faster if that's known.
        let loss = match self.layout.outputs {
            1 => self.judge::<FASTEST>(1, batch.len(), scale),
            outputs => self.judge::<FASTEST>(outputs, batch.len(), scale),
        };
        self.look_back::<FASTEST>();
        // Zero times a number is zero, and otherwise it isn't.
        let mut zeros = [loss * 0.0; 8];
        for row in &self.gradient {
            add(&mut zeros, 0.0, row);
        }
        if zeros != [0.0; 8] {
            return Err(TrainError::Diverged);
        }

        // Not `powi`, whose result may differ between platforms.
        decay[0] *= BETA_1;
        decay[1] *= BETA_2;
        let corrections = decay.map(|decay| 1.0 - decay);
        let factors = corrections.map(|correction| 1.0 / correction);
        // One long loop over all of them is what compilers turn into good code.
        let params = self.params.as_flattened_mut().iter_mut();
        let wanted = self.gradient.as_flattened().iter().zip(&self.of_inputs);
        let first_moment = self.first_moment.as_flattened_mut().iter_mut();
        let moments = first_moment.zip(self.second_moment.as_flattened_mut());
        for ((param, (gradient, of_inputs)), (m, v)) in params.zip(wanted).zip(moments) {
            let gradient = if FASTEST { scale * gradient } else { *gradient };
            let gradient =
                gradient + update.pull * *param + update.focus * of_inputs * sign(*param);
            *m = BETA_1 * *m + (1.0 - BETA_1) * gradient;
            *v = BETA_2 * *v + (1.0 - BETA_2) * gradient * gradient;
            let (m, v) = if FASTEST {
                (*m * factors[0], *v * factors[1])
            } else {
                (*m / corrections[0], *v / corrections[1])
            };
            *param -= update.learning_rate * (m / (v.sqrt() + EPSILON));
        }
        Ok(loss * scale)
    }

    /// Runs the network for every sample. Afterwards `outputs` has the logits.
    #[inline(always)]
    fn listen<const FASTEST: bool>(&mut self) {
        let count = self.batch.len();
        let highest = self.layout.layers.len() - 1;
        for (l, &layer) in self.layout.layers.iter().enumerate() {
            let (below, values) = self.values.split_at_mut(l);
            let below = below.last();
            let source = |sample: usize| match below {
                None => &self.lessons.records[self.batch[sample]..][..layer.below],
                Some(values) => &values[sample * (values.len() / count)..][..layer.below],
            };
            let said = &mut self.said[l];
            said.resize(layer.groups() * count, [0.0; 8]);
            let rows = self.params[layer.rows()].chunks_exact(layer.length());
            for (said, rows) in said.chunks_exact_mut(count).zip(rows) {
                let (rows, bias) = (&rows[..layer.below], &rows[layer.below]);
                for (four, said) in said.as_chunks_mut::<SUMS>().0.iter_mut().enumerate() {
                    let factors = std::array::from_fn(|n| source(SUMS * four + n));
                    *said = if FASTEST {
                        weigh([*bias; SUMS], rows, factors)
                    } else {
                        weigh_like_dot(bias, rows, factors)
                    };
                }
            }
            for value in said.as_flattened_mut() {
                *value = if *value > 0.0 { *value } else { 0.0 };
            }
            if l < highest {
                let stride = layer.stride();
                let values = &mut values[0];
                values.resize(count * stride, 0.0);
                turn(said, count, values, stride);
                for values in values.chunks_exact_mut(stride) {
                    values[layer.neurons] = 1.0;
                }
            }
        }

        let (outputs, neurons) = (self.layout.outputs, self.layout.last.neurons);
        let said = &self.said[highest];
        let weights = &self.params[self.layout.last.rows().end..self.layout.biases_at];
        let biases = self.params[self.layout.biases_at..].as_flattened();
        self.outputs.resize(count * outputs, 0.0);
        for (four, logits) in self.outputs.chunks_exact_mut(SUMS * outputs).enumerate() {
            for (o, bias) in biases[..outputs].iter().enumerate() {
                let said = said[SUMS * four..].chunks(count).map(|said| &said[..SUMS]);
                let pairs = said.zip(weights[o..].iter().step_by(outputs));
                let sums = if FASTEST {
                    products(pairs)
                } else {
                    products_like_dot(pairs, neurons)
                };
                for n in 0..SUMS {
                    logits[n * outputs + o] = sums[n] + bias;
                }
            }
        }
    }

    /// Turns logits into what's wrong with them: how [`sample_loss`](crate::domain::sample_loss) changes with
    /// each. Returns the sum of all losses if somebody needs it. Only the first samples count.
    #[inline(always)]
    fn judge<const FASTEST: bool>(&mut self, outputs: usize, samples: usize, scale: f32) -> f32 {
        let lessons = &self.lessons;
        for (logits, start) in self.outputs.chunks_exact_mut(outputs).zip(&self.batch) {
            let [_, _, leans] = lessons.asked(*start, outputs);
            for (logit, lean) in logits.iter_mut().zip(leans) {
                *logit -= lean;
            }
        }
        let is_flag = self.activation == Activation::Sigmoid;
        let starts = &self.batch[..samples];
        let mut total = 0.0;
        if is_flag && self.order != Order::OutputByOutput {
            // Nobody needs the loss, only that it's a number.
            total += self.outputs[..samples * outputs]
                .iter()
                .fold(0.0, |sum, x| sum + x * 0.0);
        } else {
            self.losses.clear();
            self.losses.resize(self.outputs.len(), 0.0);
            if is_flag {
                for (losses, logits) in self.losses.chunks_mut(8).zip(self.outputs.chunks(8)) {
                    let mut eight = [0.0; 8];
                    eight[..logits.len()].copy_from_slice(logits);
                    let powers = exp_eight(eight.map(|logit: f32| -logit.abs()));
                    losses.copy_from_slice(&powers.map(ln_1p)[..logits.len()]);
                }
            }
            let logits = self.outputs.chunks_exact(outputs);
            for ((logits, rest), start) in logits.zip(self.losses.chunks_exact(outputs)).zip(starts)
            {
                let [targets, weights, _] = lessons.asked(*start, outputs);
                let mut sum = -0.0;
                for (((&z, &t), weight), rest) in logits.iter().zip(targets).zip(weights).zip(rest)
                {
                    sum += weight
                        * if is_flag {
                            z.max(0.0) - z * t + rest
                        } else {
                            (z - t) * (z - t)
                        };
                }
                total += sum / outputs as f32;
            }
        }

        if is_flag {
            sigmoids(&mut self.outputs);
        }
        for (values, start) in self.outputs.chunks_exact_mut(outputs).zip(starts) {
            let [targets, weights, _] = lessons.asked(*start, outputs);
            for ((value, target), weight) in values.iter_mut().zip(targets).zip(weights) {
                let error = *value - target;
                let slope = if is_flag { error } else { 2.0 * error };
                let error = weight * slope / outputs as f32;
                *value = if FASTEST { error } else { error * scale };
            }
        }
        self.outputs[samples * outputs..].fill(0.0);
        total
    }

    /// Works out the gradient from what's wrong with the outputs.
    #[inline(always)]
    fn look_back<const FASTEST: bool>(&mut self) {
        let (count, outputs, last) = (self.batch.len(), self.layout.outputs, self.layout.last);
        let highest = self.layout.layers.len() - 1;
        let weights = &self.params[last.rows().end..self.layout.biases_at];
        let (gradients, biases) = self.gradient[last.rows().end..].split_at_mut(weights.len());
        let said = self.said[highest].chunks_exact(count);
        for (gradients, said) in gradients.chunks_exact_mut(outputs).zip(said) {
            for (o, gradient) in gradients.iter_mut().enumerate() {
                *gradient = [0.0; 8];
                for (said, error) in said.iter().zip(self.outputs[o..].iter().step_by(outputs)) {
                    add(gradient, *error, said);
                }
            }
        }
        biases.fill([0.0; 8]);
        for errors in self.outputs.chunks_exact(outputs) {
            for (sum, error) in biases.as_flattened_mut().iter_mut().zip(errors) {
                *sum += error;
            }
        }

        let one_by_one = self.order == Order::OutputByOutput && outputs > 1;
        let per_sample = if one_by_one { outputs } else { 1 };
        let errors = count * per_sample;
        self.blame.resize(last.groups() * errors, [0.0; 8]);
        for (blame, weights) in self
            .blame
            .chunks_exact_mut(errors)
            .zip(weights.chunks_exact(outputs))
        {
            if one_by_one {
                let rows = weights.iter().cycle();
                for ((blame, error), row) in blame.iter_mut().zip(&self.outputs).zip(rows) {
                    *blame = row.map(|weight| error * weight);
                }
                continue;
            }
            for (four, blame) in blame.as_chunks_mut::<SUMS>().0.iter_mut().enumerate() {
                let errors = |n| &self.outputs[(SUMS * four + n) * outputs..][..outputs];
                *blame = weigh([[0.0; 8]; SUMS], weights, std::array::from_fn(errors));
            }
        }

        for (l, &layer) in self.layout.layers.iter().enumerate().rev() {
            if one_by_one {
                let said = self.said[l]
                    .iter()
                    .flat_map(|said| std::iter::repeat_n(said, outputs));
                for (blame, said) in self.blame.iter_mut().zip(said) {
                    blame_only(blame, said);
                }
            } else {
                blame_only(self.blame.as_flattened_mut(), self.said[l].as_flattened());
            }
            let below = l.checked_sub(1).map(|below| self.layout.layers[below]);
            let values = below.map_or(&self.lessons.records, |_| &self.values[l - 1]);
            self.sources.clear();
            for (sample, start) in self.batch.iter().enumerate() {
                let start = below.map_or(*start, |below| sample * below.stride());
                self.sources.extend(std::iter::repeat_n(start, per_sample));
            }
            let gradients = self.gradient[layer.rows()].chunks_exact_mut(layer.length());
            for (gradients, blame) in gradients.zip(self.blame.chunks_exact(errors)) {
                for (four, gradients) in gradients.as_chunks_mut::<SUMS>().0.iter_mut().enumerate()
                {
                    *gradients = gather(blame, values, &self.sources, SUMS * four);
                }
            }

            let Some(below) = below else { break };
            let width = 8 * layer.groups();
            self.blamed.resize(errors * width, 0.0);
            turn(&self.blame, errors, &mut self.blamed, width);
            self.turned.clear();
            self.turned.resize(below.groups() * width, [0.0; 8]);
            let rows = self.params[layer.rows()].chunks_exact(layer.length());
            for (group, rows) in rows.enumerate() {
                for (i, row) in rows[..layer.below].iter().enumerate() {
                    let turned = &mut self.turned[i / 8 * width + 8 * group..][..8];
                    for (turned, weight) in turned.iter_mut().zip(row) {
                        turned[i % 8] = *weight;
                    }
                }
            }
            self.blame.resize(below.groups() * errors, [0.0; 8]);
            let groups = self.blame.chunks_exact_mut(errors);
            for (blame, weights) in groups.zip(self.turned.chunks_exact(width)) {
                for (four, blame) in blame.as_chunks_mut::<SUMS>().0.iter_mut().enumerate() {
                    let blamed = |n| &self.blamed[(SUMS * four + n) * width..][..width];
                    let blamed = std::array::from_fn(blamed);
                    *blame = if FASTEST {
                        weigh_in_pairs(weights, blamed)
                    } else {
                        weigh([[0.0; 8]; SUMS], weights, blamed)
                    };
                }
            }
        }
    }
}

/// From a row per sample for each group of eight neurons to one sample after the other.
#[inline(always)]
fn turn(rows: &[Eight], samples: usize, values: &mut [f32], stride: usize) {
    for (group, rows) in rows.chunks_exact(samples).enumerate() {
        for (row, values) in rows.iter().zip(values.chunks_exact_mut(stride)) {
            values[8 * group..][..8].copy_from_slice(row);
        }
    }
}

/// Four sums of all rows, each with factors of its own.
#[inline(always)]
fn weigh(mut sums: [Eight; SUMS], rows: &[Eight], factors: [&[f32]; SUMS]) -> [Eight; SUMS] {
    let factors = factors.map(|factors| &factors[..rows.len()]);
    for (i, row) in rows.iter().enumerate() {
        for n in 0..SUMS {
            add(&mut sums[n], factors[n][i], row);
        }
    }
    sums
}

/// The same in the order of [`dot`](nemalite::inference::dot), and with the biases.
#[inline(always)]
fn weigh_like_dot(bias: &Eight, rows: &[Eight], factors: [&[f32]; SUMS]) -> [Eight; SUMS] {
    let (eights, rest) = rows.as_chunks::<8>();
    let tail = factors.map(|factors| &factors[8 * eights.len()..]);
    // Sums of floats start with -0.0, the only number that changes nothing.
    let tail = weigh([[-0.0; 8]; SUMS], rest, tail);
    let mut sums = [[0.0; 8]; SUMS];
    if !eights.is_empty() {
        sums = [[-0.0; 8]; SUMS];
        for lane in 0..8 {
            plus(&mut sums, &lane_of(lane, eights, factors));
        }
    }
    plus(&mut sums, &tail);
    plus(&mut sums, &[*bias; SUMS]);
    sums
}

/// The same with eight sums that are added up in pairs.
#[inline(always)]
fn weigh_in_pairs(rows: &[Eight], factors: [&[f32]; SUMS]) -> [Eight; SUMS] {
    let lane = |lane| lane_of(lane, rows.as_chunks::<8>().0, factors);
    let both = |mut a: [Eight; SUMS], b: [Eight; SUMS]| {
        plus(&mut a, &b);
        a
    };
    let four = both(both(lane(0), lane(1)), both(lane(2), lane(3)));
    both(four, both(both(lane(4), lane(5)), both(lane(6), lane(7))))
}

/// Four sums of every eighth row.
#[inline(always)]
fn lane_of(lane: usize, eights: &[[Eight; 8]], factors: [&[f32]; SUMS]) -> [Eight; SUMS] {
    let factors = factors.map(|factors| &factors.as_chunks::<8>().0[..eights.len()]);
    let mut sums = [[0.0; 8]; SUMS];
    for (i, rows) in eights.iter().enumerate() {
        for n in 0..SUMS {
            add(&mut sums[n], factors[n][i][lane], &rows[lane]);
        }
    }
    sums
}

/// Four sums of all rows for four values in a row. Those of each error start somewhere else.
#[inline(always)]
fn gather(rows: &[Eight], values: &[f32], starts: &[usize], offset: usize) -> [Eight; SUMS] {
    let mut sums = [[0.0; 8]; SUMS];
    for (row, start) in rows.iter().zip(starts) {
        let factors = &values[start + offset..][..SUMS];
        for n in 0..SUMS {
            add(&mut sums[n], factors[n], row);
        }
    }
    sums
}

/// What four samples mean to an output: sums of the products of what the neurons say and their weights, in
/// the order of [`dot`](nemalite::inference::dot).
#[inline(always)]
fn products_like_dot<'a>(
    groups: impl Iterator<Item = (&'a [Eight], &'a Eight)>,
    neurons: usize,
) -> [f32; SUMS] {
    let (mut lanes, mut tail) = ([[0.0; 8]; SUMS], [-0.0; SUMS]);
    for (group, (said, weights)) in groups.enumerate() {
        for n in 0..SUMS {
            if 8 * (group + 1) <= neurons {
                add_products(&mut lanes[n], &said[n], weights);
            } else {
                for i in 0..neurons % 8 {
                    tail[n] += said[n][i] * weights[i];
                }
            }
        }
    }
    std::array::from_fn(|n: usize| lanes[n].iter().sum::<f32>() + tail[n])
}

/// The same with eight sums that are added up in pairs.
#[inline(always)]
fn products<'a>(groups: impl Iterator<Item = (&'a [Eight], &'a Eight)>) -> [f32; SUMS] {
    let mut lanes = [[0.0; 8]; SUMS];
    for (said, weights) in groups {
        for n in 0..SUMS {
            add_products(&mut lanes[n], &said[n], weights);
        }
    }
    std::array::from_fn(|n: usize| {
        let [a, b, c, d, e, f, g, h] = lanes[n];
        ((a + b) + (c + d)) + ((e + f) + (g + h))
    })
}

#[inline(always)]
fn add_products(sums: &mut Eight, a: &Eight, b: &Eight) {
    for i in 0..8 {
        sums[i] += a[i] * b[i];
    }
}

/// Whoever didn't say anything isn't to blame.
#[inline(always)]
fn blame_only(blame: &mut [f32], said: &[f32]) {
    for (blame, said) in blame.iter_mut().zip(said) {
        *blame = if *said > 0.0 { *blame } else { 0.0 };
    }
}

/// 1 or -1, and 0 for 0. A neuron that isn't there must stay that way.
#[inline(always)]
fn sign(value: f32) -> f32 {
    let positive = if value > 0.0 { 1.0 } else { 0.0 };
    let negative = if value < 0.0 { 1.0 } else { 0.0 };
    positive - negative
}

/// `sum += factor * row`
#[inline(always)]
fn add(sum: &mut Eight, factor: f32, row: &Eight) {
    for i in 0..8 {
        sum[i] += factor * row[i];
    }
}

#[inline(always)]
fn plus(sums: &mut [Eight; SUMS], others: &[Eight; SUMS]) {
    for n in 0..SUMS {
        for i in 0..8 {
            sums[n][i] += others[n][i];
        }
    }
}
