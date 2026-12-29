use nemalite::domain::{Activation, Shape};
use nemalite::{FunctionSpec, WeightArtifact};

use super::lanes;
use crate::domain::{EncodedSample, Rng, TrainingSession, loss_gradient, sample_loss};
use crate::ports::{ModelTrainer, Practice, TrainError};

/// How [`SimpleMlpTrainer`] trains. Other values give other weights for the same labels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainerConfig {
    pub learning_rate: f32,
    pub batch_size: usize,
    /// Upper bound for passes over the data in [`ModelTrainer::fit`].
    pub max_epochs: usize,
    /// Mean training loss at which `fit` stops early.
    pub target_loss: f32,
    /// Mini-batches per [`ModelTrainer::step`].
    pub batches_per_step: usize,
    /// How strongly [`ModelTrainer::practise`] prefers small weights. It counts like this many more
    /// labels, so the more labels there are, the less it matters.
    pub modesty: f32,
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            batch_size: 32,
            max_epochs: 400,
            target_loss: 0.01,
            batches_per_step: 8,
            modesty: 0.2,
        }
    }
}

/// Mini-batch backpropagation with Adam, single-threaded and fully deterministic.
#[derive(Clone, Debug, Default)]
pub struct SimpleMlpTrainer {
    pub config: TrainerConfig,
}

impl ModelTrainer for SimpleMlpTrainer {
    /// He initialization, which suits ReLU; biases start at zero.
    fn initialize_in(&self, spec: &FunctionSpec, shape: Shape, rng: &mut Rng) -> WeightArtifact {
        let mut weights = WeightArtifact::zeroed_in(spec, shape);
        let mut params = weights.params.as_mut_slice();
        let widths = weights.shape.widths();
        for (inputs, neurons) in widths.clone().zip(widths.skip(1)) {
            let (weights, rest) = params.split_at_mut(inputs * neurons);
            let limit = (6.0 / inputs as f32).sqrt();
            weights.fill_with(|| rng.between(-limit, limit));
            params = &mut rest[neurons..];
        }
        weights
    }

    fn fit(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
    ) -> Result<f32, TrainError> {
        if samples.is_empty() {
            return Err(TrainError::NoData);
        }
        let mut order: Vec<usize> = (0..samples.len()).collect();
        let mut backprop = Backprop::new(session.weights.shape, Sweep::PerOutput);
        let mut epoch_loss = f32::INFINITY;

        for _ in 0..self.config.max_epochs {
            session.rng.shuffle(&mut order);
            let mut sum = 0.0;
            for batch in order.chunks(self.config.batch_size) {
                let rate = self.config.learning_rate;
                let batch_loss =
                    self.update(session, &mut backprop, samples, batch, rate, (0.0, 0.0))?;
                sum += batch_loss * batch.len() as f32;
            }
            epoch_loss = sum / samples.len() as f32;
            if epoch_loss <= self.config.target_loss {
                break;
            }
        }
        Ok(epoch_loss)
    }

    fn step(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
    ) -> Result<f32, TrainError> {
        if samples.is_empty() {
            return Err(TrainError::NoData);
        }
        let mut backprop = Backprop::new(session.weights.shape, Sweep::PerOutput);
        let mut batch = vec![0; self.config.batch_size];
        let mut sum = 0.0;
        for _ in 0..self.config.batches_per_step {
            batch.fill_with(|| session.rng.below(samples.len()));
            let rate = self.config.learning_rate;
            sum += self.update(session, &mut backprop, samples, &batch, rate, (0.0, 0.0))?;
        }
        Ok(sum / self.config.batches_per_step as f32)
    }

    fn practise(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
        updates: usize,
    ) -> Result<(), TrainError> {
        let practice = Practice {
            updates,
            learning_rate: self.config.learning_rate,
            modesty: self.config.modesty,
            focus: 0.0,
        };
        if samples.is_empty() {
            return Err(TrainError::NoData);
        }
        self.practise_slowly(session, samples, practice)
    }

    fn practise_like(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
        practice: Practice,
    ) -> Result<(), TrainError> {
        if samples.is_empty() {
            return Err(TrainError::NoData);
        }
        if let Some(done) = lanes::practise(session, samples, self.config.batch_size, practice) {
            return done;
        }
        self.practise_slowly(session, samples, practice)
    }
}

impl SimpleMlpTrainer {
    fn practise_slowly(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
        practice: Practice,
    ) -> Result<(), TrainError> {
        let mut backprop = Backprop::new(session.weights.shape, Sweep::Once);
        let mut batch = vec![0; self.config.batch_size];
        let Practice { updates, .. } = practice;
        let modesty = practice.modesty / samples.len() as f32;
        // The loss of late, or 1 where a loss says by itself how likely the labels are.
        let mut noise = 1.0;
        for update in 0..updates {
            // Full speed for the first half, then slower and slower.
            let left = (updates - update) as f32 / updates as f32;
            let rate = practice.learning_rate * (2.0 * left).clamp(0.02, 1.0);
            batch.fill_with(|| session.rng.below(samples.len()));
            let pull = modesty * noise;
            let pulls = (pull, practice.focus / samples.len() as f32);
            let loss = self.update(session, &mut backprop, samples, &batch, rate, pulls)?;
            if session.weights.activation == Activation::Identity {
                noise = if update == 0 {
                    loss
                } else {
                    0.95 * noise + 0.05 * loss
                };
            }
        }
        Ok(())
    }

    /// One Adam update on the samples at the given indices. Returns their mean loss.
    ///
    /// `pull` is how much each weight wants to be zero, next to what the samples want, and `focus` the same for
    /// those of the inputs, however small they are already.
    fn update(
        &self,
        session: &mut TrainingSession,
        backprop: &mut Backprop,
        samples: &[EncodedSample],
        batch: &[usize],
        learning_rate: f32,
        (pull, focus): (f32, f32),
    ) -> Result<f32, TrainError> {
        const BETA_1: f32 = 0.9;
        const BETA_2: f32 = 0.999;
        const EPSILON: f32 = 1e-8;

        let loss = backprop.run(&session.weights, batch.iter().map(|&i| &samples[i]));
        if pull > 0.0 {
            accumulate(&mut backprop.gradient, pull, &session.weights.params);
        }
        if focus > 0.0 {
            let shape = session.weights.shape;
            let inputs = shape.inputs * shape.hidden_layers()[0];
            let weights = session.weights.params[..inputs].iter();
            for (gradient, weight) in backprop.gradient.iter_mut().zip(weights) {
                *gradient += focus * lanes::sign(*weight);
            }
        }
        if !loss.is_finite() || backprop.gradient.iter().any(|g| !g.is_finite()) {
            return Err(TrainError::Diverged);
        }

        // Not `powi`, whose result may differ between platforms.
        session.decay[0] *= BETA_1;
        session.decay[1] *= BETA_2;
        let [correction_1, correction_2] = session.decay.map(|decay| 1.0 - decay);
        for (((param, &gradient), m), v) in session
            .weights
            .params
            .iter_mut()
            .zip(&backprop.gradient)
            .zip(&mut session.first_moment)
            .zip(&mut session.second_moment)
        {
            *m = BETA_1 * *m + (1.0 - BETA_1) * gradient;
            *v = BETA_2 * *v + (1.0 - BETA_2) * gradient * gradient;
            let step = (*m / correction_1) / ((*v / correction_2).sqrt() + EPSILON);
            *param -= learning_rate * step;
        }
        Ok(loss)
    }
}

/// How errors travel from the outputs down to the input. Both give the same gradient, except for
/// rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sweep {
    /// One output after the other. Slow for many of them, but that is how networks of a fixed size
    /// have always been trained, down to the last bit.
    PerOutput,
    /// All outputs together.
    Once,
}

/// Reusable buffers for computing gradients.
#[derive(Debug)]
struct Backprop {
    sweep: Sweep,
    gradient: Vec<f32>,
    /// Activations of all hidden layers, one layer after the other.
    hidden: Vec<f32>,
    logits: Vec<f32>,
    output_delta: Vec<f32>,
    /// How the loss changes with the neurons of the layer at hand, and with those of the one below.
    delta: Vec<f32>,
    delta_below: Vec<f32>,
}

impl Backprop {
    fn new(shape: Shape, sweep: Sweep) -> Self {
        Self {
            sweep,
            gradient: vec![0.0; shape.param_count()],
            hidden: vec![0.0; shape.hidden],
            logits: vec![0.0; shape.outputs],
            output_delta: vec![0.0; shape.outputs],
            delta: Vec::new(),
            delta_below: Vec::new(),
        }
    }

    /// Leaves the mean gradient of the batch in `self.gradient` and returns the mean loss.
    fn run<'a>(
        &mut self,
        weights: &WeightArtifact,
        batch: impl ExactSizeIterator<Item = &'a EncodedSample>,
    ) -> f32 {
        let scale = 1.0 / batch.len() as f32;
        let network = weights.network();
        let layers = Layer::all(weights.shape);
        let (output, below) = layers.split_last().expect("there is an output layer");
        let mut total = 0.0;
        self.gradient.fill(0.0);

        for sample in batch {
            network.logits(&sample.input, &mut self.hidden, &mut self.logits);
            total += sample_loss(weights.activation, &self.logits, sample);
            loss_gradient(
                weights.activation,
                &self.logits,
                sample,
                &mut self.output_delta,
            );

            self.delta.clear();
            for (o, delta) in self.output_delta.iter().map(|d| d * scale).enumerate() {
                output.accumulate(&mut self.gradient, o, delta, &sample.input, &self.hidden);
                let row = &weights.params[output.row(o)];
                match self.sweep {
                    // The order of additions decides about the last bits of the gradient, and so about
                    // everybody's weights.
                    Sweep::PerOutput => {
                        self.delta.clear();
                        self.delta.extend(row.iter().map(|weight| delta * weight));
                        for layer in below.iter().rev() {
                            layer.descend(
                                &mut self.gradient,
                                &mut self.delta,
                                &mut self.delta_below,
                                weights,
                                &sample.input,
                                &self.hidden,
                            );
                        }
                    }
                    Sweep::Once => {
                        self.delta.resize(row.len(), 0.0);
                        accumulate(&mut self.delta, delta, row);
                    }
                }
            }
            if self.sweep == Sweep::Once {
                for layer in below.iter().rev() {
                    layer.descend(
                        &mut self.gradient,
                        &mut self.delta,
                        &mut self.delta_below,
                        weights,
                        &sample.input,
                        &self.hidden,
                    );
                }
            }
        }
        total * scale
    }
}

/// Where one layer finds its parameters and values.
#[derive(Clone, Copy, Debug)]
struct Layer {
    inputs: usize,
    /// Position of its weights in [`WeightArtifact::params`].
    weights_at: usize,
    biases_at: usize,
    /// Position of its inputs among all hidden neurons, or `None` for the input of the network.
    inputs_at: Option<usize>,
    /// Position of its own neurons there. Meaningless for the output layer.
    neurons_at: usize,
}

impl Layer {
    fn all(shape: Shape) -> Vec<Self> {
        let (mut params, mut neurons_at, mut inputs_at) = (0, 0, None);
        (shape.widths().zip(shape.widths().skip(1)))
            .map(|(inputs, neurons)| {
                let layer = Self {
                    inputs,
                    weights_at: params,
                    biases_at: params + inputs * neurons,
                    inputs_at,
                    neurons_at,
                };
                params = layer.biases_at + neurons;
                inputs_at = Some(neurons_at);
                neurons_at += neurons;
                layer
            })
            .collect()
    }

    /// The weights of one neuron.
    fn row(&self, neuron: usize) -> std::ops::Range<usize> {
        let start = self.weights_at + neuron * self.inputs;
        start..start + self.inputs
    }

    /// Passes errors on: `delta` says how the loss changes with the neurons of this layer, and
    /// afterwards with those of the layer below.
    fn descend(
        &self,
        gradient: &mut [f32],
        delta: &mut Vec<f32>,
        delta_below: &mut Vec<f32>,
        weights: &WeightArtifact,
        input: &[f32],
        hidden: &[f32],
    ) {
        delta_below.clear();
        delta_below.resize(self.inputs, 0.0);
        for (neuron, &delta) in delta.iter().enumerate() {
            if hidden[self.neurons_at + neuron] <= 0.0 {
                continue;
            }
            self.accumulate(gradient, neuron, delta, input, hidden);
            if self.inputs_at.is_some() {
                accumulate(delta_below, delta, &weights.params[self.row(neuron)]);
            }
        }
        std::mem::swap(delta, delta_below);
    }

    /// Adds what a change of `delta` in one neuron means for its weights and bias.
    fn accumulate(
        &self,
        gradient: &mut [f32],
        neuron: usize,
        delta: f32,
        input: &[f32],
        hidden: &[f32],
    ) {
        let input = match self.inputs_at {
            Some(at) => &hidden[at..at + self.inputs],
            None => input,
        };
        accumulate(&mut gradient[self.row(neuron)], delta, input);
        gradient[self.biases_at + neuron] += delta;
    }
}

/// `target += factor * values`
fn accumulate(target: &mut [f32], factor: f32, values: &[f32]) {
    for (slot, value) in target.iter_mut().zip(values) {
        *slot += factor * value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{RawSample, Stake};
    use nemalite::domain::{Feature, Hidden, SpecHash};

    const INPUTS: &[Feature] = &[Feature::real("a"), Feature::real("b"), Feature::real("c")];
    const FLAGS: &[Feature] = &[Feature::flag("x"), Feature::flag("y")];
    const NUMBER: &[Feature] = &[Feature::real("x")];

    fn spec(activation: Activation, outputs: &'static [Feature]) -> FunctionSpec {
        FunctionSpec {
            hash: SpecHash::from_raw(1),
            name: "f",
            module: "tests",
            behavior: "",
            inputs: INPUTS,
            outputs,
            activation,
            hidden: Hidden::Neurons(5),
            sealed: false,
            crate_root: "",
        }
    }

    fn session(spec: &FunctionSpec, seed: u64) -> TrainingSession {
        let mut rng = Rng::seeded(seed);
        let weights = SimpleMlpTrainer::default().initialize(spec, &mut rng);
        TrainingSession::new(weights, rng)
    }

    /// Random weights in any shape.
    fn weights_in(spec: &FunctionSpec, hidden: &[usize], seed: u64) -> WeightArtifact {
        let shape = Shape::deep(spec.inputs.len(), hidden, spec.outputs.len());
        let mut rng = Rng::seeded(seed);
        let mut weights = WeightArtifact::zeroed_in(spec, shape);
        weights.params.fill_with(|| rng.between(-1.0, 1.0));
        weights
    }

    /// Compares backpropagation with a numerical derivative for every single parameter.
    fn check_gradient(spec: &FunctionSpec, samples: &[EncodedSample]) {
        check_gradient_of(&session(spec, 3).weights, samples);
        for seed in 0..5 {
            check_gradient_of(&weights_in(spec, &[5, 4], seed), samples);
            check_gradient_of(&weights_in(spec, &[4, 3, 6], seed), samples);
        }
    }

    fn check_gradient_of(weights: &WeightArtifact, samples: &[EncodedSample]) {
        check_sweep(Sweep::PerOutput, weights, samples);
        check_sweep(Sweep::Once, weights, samples);
    }

    fn check_sweep(sweep: Sweep, weights: &WeightArtifact, samples: &[EncodedSample]) {
        let mean_loss = |weights: &WeightArtifact| {
            Backprop::new(weights.shape, sweep).run(weights, samples.iter()) as f64
        };
        let mut backprop = Backprop::new(weights.shape, sweep);
        backprop.run(weights, samples.iter());

        for i in 0..weights.params.len() {
            // Small enough not to step across the kink of a ReLU for the samples used here.
            const H: f32 = 1e-3;
            let (mut up, mut down) = (weights.clone(), weights.clone());
            up.params[i] += H;
            down.params[i] -= H;
            let numerical = ((mean_loss(&up) - mean_loss(&down)) / (2.0 * H as f64)) as f32;
            let analytical = backprop.gradient[i];
            assert!(
                (numerical - analytical).abs() < 3e-4,
                "parameter {i}: numerical {numerical}, backprop {analytical}"
            );
        }
    }

    #[test]
    fn backprop_matches_numerical_gradient() {
        let flags = spec(Activation::Sigmoid, FLAGS);
        let sample = |input: [f32; 3], target: [f32; 2]| {
            RawSample::new(input, target).encode(&flags).unwrap()
        };
        check_gradient(
            &flags,
            &[
                sample([0.3, -0.8, 0.5], [1.0, 0.0]),
                sample([-0.6, 0.2, 0.9], [0.0, 0.0]),
            ],
        );
        let stakes = [(2.5, 1.5), (0.3, -4.0)].map(|(weight, lean)| Stake { weight, lean });
        let mut staked = sample([0.3, -0.8, 0.5], [1.0, 0.0]);
        staked.stakes = stakes.to_vec();
        check_gradient(&flags, &[staked, sample([-0.6, 0.2, 0.9], [0.0, 0.0])]);

        let number = spec(Activation::Identity, NUMBER);
        let sample =
            |input: [f32; 3], target: f32| RawSample::new(input, [target]).encode(&number).unwrap();
        check_gradient(
            &number,
            &[
                sample([0.3, -0.8, 0.5], 0.7),
                sample([0.1, 0.4, -0.9], -0.2),
            ],
        );
    }

    #[test]
    fn training_is_deterministic() {
        let spec = spec(Activation::Identity, NUMBER);
        let samples = [RawSample::new([0.1, 0.2, 0.3], [0.5])
            .encode(&spec)
            .unwrap()];
        let train = || {
            let mut session = session(&spec, 9);
            SimpleMlpTrainer::default()
                .step(&mut session, &samples)
                .unwrap();
            session.weights
        };
        assert_eq!(train(), train());
    }

    fn noisy_differences(spec: &FunctionSpec, count: usize) -> Vec<EncodedSample> {
        let mut rng = Rng::seeded(8);
        let mut sample = || {
            let input = [(); 3].map(|()| rng.between(-1.0, 1.0));
            let target = (input[0] - input[1]).abs() + rng.between(-0.3, 0.3);
            RawSample::new(input, [target]).encode(spec).unwrap()
        };
        (0..count).map(|_| sample()).collect()
    }

    #[test]
    fn practice_ends_calmer_than_steps() {
        let spec = spec(Activation::Identity, NUMBER);
        let samples = noisy_differences(&spec, 400);
        let trainer = SimpleMlpTrainer::default();
        // How much the loss still jumps around when training is over.
        let unrest = |train: &dyn Fn(&mut TrainingSession, usize)| {
            let losses: Vec<f64> = (0..20)
                .map(|extra| {
                    let mut session = session(&spec, 1);
                    train(&mut session, extra);
                    crate::domain::losses(&session.weights, &samples)
                        .iter()
                        .map(|&loss| f64::from(loss))
                        .sum::<f64>()
                        / samples.len() as f64
                })
                .collect();
            let mean = losses.iter().sum::<f64>() / 20.0;
            losses.iter().map(|loss| (loss - mean).abs()).sum::<f64>() / 20.0
        };
        let practice = unrest(&|session, extra| {
            (trainer.practise(session, &samples, 800 + 8 * extra)).unwrap();
        });
        let steps = unrest(&|session, extra| {
            for _ in 0..100 + extra {
                trainer.step(session, &samples).unwrap();
            }
        });
        assert!(practice < 0.5 * steps, "{practice} and {steps}");
    }

    #[test]
    fn few_labels_give_small_weights() {
        let spec = spec(Activation::Sigmoid, &FLAGS[..1]);
        let size = |labels: usize| {
            let samples: Vec<_> = (0..labels)
                .map(|i| {
                    let x = if i % 2 == 0 { 0.5 } else { -0.5 };
                    let target = f32::from(u8::from(x > 0.0));
                    (RawSample::new([x, 0.0, 0.0], [target]).encode(&spec)).unwrap()
                })
                .collect();
            let mut session = session(&spec, 1);
            let trainer = SimpleMlpTrainer::default();
            trainer.practise(&mut session, &samples, 3000).unwrap();
            crate::domain::losses(&session.weights, &samples)[0]
        };
        // The same two inputs over and over, so only their number differs.
        let (few, many) = (size(4), size(400));
        assert!(few > 5.0 * many, "{few} and {many}");
    }

    #[test]
    fn fits_a_nonlinear_regression() {
        let spec = spec(Activation::Identity, NUMBER);
        let mut rng = Rng::seeded(5);
        let samples: Vec<_> = (0..256)
            .map(|_| {
                let input = [(); 3].map(|()| rng.between(-1.0, 1.0));
                RawSample::new(input, [(input[0] - input[1]).abs()])
                    .encode(&spec)
                    .unwrap()
            })
            .collect();
        let trainer = SimpleMlpTrainer {
            config: TrainerConfig {
                target_loss: 1e-3,
                ..TrainerConfig::default()
            },
        };
        let loss = trainer.fit(&mut session(&spec, 1), &samples).unwrap();
        assert!(loss <= 1e-3, "loss {loss}");
    }

    #[test]
    fn divergence_leaves_the_last_good_weights() {
        let spec = spec(Activation::Identity, NUMBER);
        let mut session = session(&spec, 1);
        let before = session.weights.clone();
        let poison = [EncodedSample {
            input: vec![1.0; 3],
            target: vec![f32::INFINITY],
            stakes: vec![],
        }];
        let trainer = SimpleMlpTrainer::default();
        assert_eq!(
            trainer.step(&mut session, &poison),
            Err(TrainError::Diverged)
        );
        assert_eq!(session.weights, before);
        assert_eq!(trainer.step(&mut session, &[]), Err(TrainError::NoData));
        assert_eq!(trainer.fit(&mut session, &[]), Err(TrainError::NoData));
    }

    #[test]
    fn side_by_side_is_the_same_as_one_after_the_other() {
        let trainer = SimpleMlpTrainer::default();
        for (activation, outputs, neurons) in [
            (Activation::Sigmoid, FLAGS, &[5][..]),
            (Activation::Sigmoid, FLAGS, &[16]),
            (Activation::Identity, NUMBER, &[11]),
            (Activation::Sigmoid, NUMBER, &[40]),
            (Activation::Sigmoid, FLAGS, &[7, 12]),
            (Activation::Identity, FLAGS, &[9, 4, 6]),
        ] {
            let spec = spec(activation, outputs);
            let mut rng = Rng::seeded(4);
            let samples: Vec<_> = (0..50)
                .map(|i| EncodedSample {
                    input: (0..3).map(|_| rng.between(-1.0, 1.0)).collect(),
                    target: outputs
                        .iter()
                        .map(|_| f32::from(rng.unit() < 0.5))
                        .collect(),
                    stakes: match i % 3 {
                        0 => vec![
                            Stake {
                                weight: 2.0,
                                lean: 0.3
                            };
                            outputs.len()
                        ],
                        _ => Vec::new(),
                    },
                })
                .collect();
            let shape = Shape::deep(3, neurons, outputs.len());
            let weights = trainer.initialize_in(&spec, shape, &mut rng);
            let practice = Practice {
                updates: 30,
                learning_rate: 0.02,
                modesty: 0.5,
                focus: 0.2,
            };
            let mut fast = TrainingSession::new(weights.clone(), Rng::seeded(1));
            let mut slow = TrainingSession::new(weights, Rng::seeded(1));
            for _ in 0..2 {
                trainer
                    .practise_like(&mut fast, &samples, practice)
                    .unwrap();
                trainer
                    .practise_slowly(&mut slow, &samples, practice)
                    .unwrap();
            }
            for (a, b) in fast.weights.params.iter().zip(&slow.weights.params) {
                assert!((a - b).abs() < 1e-3, "{a} and {b} with {neurons:?} neurons");
            }
        }
    }
}
