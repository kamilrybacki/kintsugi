use kintsugi::domain::Shape;
use kintsugi::{FunctionSpec, WeightArtifact};

use crate::domain::{EncodedSample, Rng, TrainingSession, loss, loss_gradient};
use crate::ports::{ModelTrainer, TrainError};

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
}

impl Default for TrainerConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            batch_size: 32,
            max_epochs: 400,
            target_loss: 0.01,
            batches_per_step: 8,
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
    fn initialize(&self, spec: &FunctionSpec, rng: &mut Rng) -> WeightArtifact {
        let mut weights = WeightArtifact::zeroed(spec);
        let shape = weights.shape;
        let layers = Layers::split(shape, &mut weights.params);
        let mut fill = |weights: &mut [f32], fan_in: usize| {
            let limit = (6.0 / fan_in as f32).sqrt();
            weights.fill_with(|| rng.between(-limit, limit));
        };
        fill(layers.hidden_weights, shape.inputs);
        fill(layers.output_weights, shape.hidden);
        layers.hidden_biases.fill(0.0);
        layers.output_biases.fill(0.0);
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
        let mut backprop = Backprop::new(session.weights.shape);
        let mut epoch_loss = f32::INFINITY;

        for _ in 0..self.config.max_epochs {
            session.rng.shuffle(&mut order);
            let mut sum = 0.0;
            for batch in order.chunks(self.config.batch_size) {
                let batch_loss = self.update(session, &mut backprop, samples, batch)?;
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
        let mut backprop = Backprop::new(session.weights.shape);
        let mut batch = vec![0; self.config.batch_size];
        let mut sum = 0.0;
        for _ in 0..self.config.batches_per_step {
            batch.fill_with(|| session.rng.below(samples.len()));
            sum += self.update(session, &mut backprop, samples, &batch)?;
        }
        Ok(sum / self.config.batches_per_step as f32)
    }
}

impl SimpleMlpTrainer {
    /// One Adam update on the samples at the given indices. Returns their mean loss.
    fn update(
        &self,
        session: &mut TrainingSession,
        backprop: &mut Backprop,
        samples: &[EncodedSample],
        batch: &[usize],
    ) -> Result<f32, TrainError> {
        const BETA_1: f32 = 0.9;
        const BETA_2: f32 = 0.999;
        const EPSILON: f32 = 1e-8;

        let loss = backprop.run(&session.weights, batch.iter().map(|&i| &samples[i]));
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
            *param -= self.config.learning_rate * step;
        }
        Ok(loss)
    }
}

/// Reusable buffers for computing gradients.
#[derive(Debug)]
struct Backprop {
    gradient: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    output_delta: Vec<f32>,
}

impl Backprop {
    fn new(shape: Shape) -> Self {
        Self {
            gradient: vec![0.0; shape.param_count()],
            hidden: vec![0.0; shape.hidden],
            logits: vec![0.0; shape.outputs],
            output_delta: vec![0.0; shape.outputs],
        }
    }

    /// Leaves the mean gradient of the batch in `self.gradient` and returns the mean loss.
    fn run<'a>(
        &mut self,
        weights: &WeightArtifact,
        batch: impl ExactSizeIterator<Item = &'a EncodedSample>,
    ) -> f32 {
        let scale = 1.0 / batch.len() as f32;
        let shape = weights.shape;
        let network = weights.network();
        let output_weights = &weights.params[shape.hidden * (shape.inputs + 1)..];
        let mut total = 0.0;
        self.gradient.fill(0.0);
        let gradient = Layers::split(shape, &mut self.gradient);

        for sample in batch {
            network.logits(&sample.input, &mut self.hidden, &mut self.logits);
            total += loss(weights.activation, &self.logits, &sample.target);
            loss_gradient(
                weights.activation,
                &self.logits,
                &sample.target,
                &mut self.output_delta,
            );

            for (o, delta) in self.output_delta.iter().map(|d| d * scale).enumerate() {
                let row = o * shape.hidden..(o + 1) * shape.hidden;
                accumulate(
                    &mut gradient.output_weights[row.clone()],
                    delta,
                    &self.hidden,
                );
                gradient.output_biases[o] += delta;

                for (h, weight) in output_weights[row].iter().enumerate() {
                    if self.hidden[h] > 0.0 {
                        let delta = delta * weight;
                        let row = h * shape.inputs..(h + 1) * shape.inputs;
                        accumulate(&mut gradient.hidden_weights[row], delta, &sample.input);
                        gradient.hidden_biases[h] += delta;
                    }
                }
            }
        }
        total * scale
    }
}

/// `target += factor * values`
fn accumulate(target: &mut [f32], factor: f32, values: &[f32]) {
    for (slot, value) in target.iter_mut().zip(values) {
        *slot += factor * value;
    }
}

/// Mutable view of a flat parameter vector, in the layout of [`WeightArtifact::params`].
struct Layers<'a> {
    hidden_weights: &'a mut [f32],
    hidden_biases: &'a mut [f32],
    output_weights: &'a mut [f32],
    output_biases: &'a mut [f32],
}

impl<'a> Layers<'a> {
    fn split(shape: Shape, params: &'a mut [f32]) -> Self {
        let (hidden_weights, rest) = params.split_at_mut(shape.hidden * shape.inputs);
        let (hidden_biases, rest) = rest.split_at_mut(shape.hidden);
        let (output_weights, output_biases) = rest.split_at_mut(shape.outputs * shape.hidden);
        Self {
            hidden_weights,
            hidden_biases,
            output_weights,
            output_biases,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::RawSample;
    use kintsugi::domain::{Activation, Feature, SpecHash};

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
            hidden: 5,
            crate_root: "",
        }
    }

    fn session(spec: &FunctionSpec, seed: u64) -> TrainingSession {
        let mut rng = Rng::seeded(seed);
        let weights = SimpleMlpTrainer::default().initialize(spec, &mut rng);
        TrainingSession::new(weights, rng)
    }

    /// Compares backpropagation with a numerical derivative for every single parameter.
    fn check_gradient(spec: &FunctionSpec, samples: &[EncodedSample]) {
        let weights = session(spec, 3).weights;
        let mean_loss = |weights: &WeightArtifact| {
            Backprop::new(weights.shape).run(weights, samples.iter()) as f64
        };
        let mut backprop = Backprop::new(weights.shape);
        backprop.run(&weights, samples.iter());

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
}
