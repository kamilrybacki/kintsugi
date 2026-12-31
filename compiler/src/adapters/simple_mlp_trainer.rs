use nemalite::domain::{Activation, Shape};
use nemalite::{FunctionSpec, WeightArtifact};

use super::lanes::{Order, Update, Workout};
use super::seal;
use crate::domain::{EncodedSample, LockedError, Pieces, Rng, TrainingSession};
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
    fn secret(&self, spec: &FunctionSpec) -> Result<u64, LockedError> {
        seal::seed(spec)
    }

    /// He initialization, which suits ReLU; biases start at zero.
    ///
    /// # Panics
    /// If there are pieces, because where to cut is up to the samples.
    fn initialize_in(&self, spec: &FunctionSpec, shape: Shape, rng: &mut Rng) -> WeightArtifact {
        assert_eq!(shape.pieces, 0, "see `Pieces::of`");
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
        let samples: Vec<_> = samples.iter().collect();
        behind_pieces(session, &samples, |session, samples| {
            let mut order: Vec<usize> = (0..samples.len()).collect();
            let mut workout = Workout::new(session, samples.iter().copied(), Order::OutputByOutput);
            let mut epoch_loss = f32::INFINITY;

            for _ in 0..self.config.max_epochs {
                session.rng.shuffle(&mut order);
                let mut sum = 0.0;
                for batch in order.chunks(self.config.batch_size) {
                    let loss = workout.update(&mut session.decay, batch, self.plain_update());
                    if loss.is_err() {
                        workout.finish(session);
                    }
                    sum += loss? * batch.len() as f32;
                }
                epoch_loss = sum / samples.len() as f32;
                if epoch_loss <= self.config.target_loss {
                    break;
                }
            }
            workout.finish(session);
            Ok(epoch_loss)
        })
    }

    fn step(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
    ) -> Result<f32, TrainError> {
        if samples.is_empty() {
            return Err(TrainError::NoData);
        }
        let TrainerConfig {
            batch_size,
            batches_per_step,
            ..
        } = self.config;
        let drawn: Vec<_> = (0..batch_size * batches_per_step)
            .map(|_| &samples[session.rng.below(samples.len())])
            .collect();
        behind_pieces(session, &drawn, |session, drawn| {
            let mut workout = Workout::new(session, drawn.iter().copied(), Order::OutputByOutput);
            let batches: Vec<_> = (0..drawn.len()).collect();
            let losses = (batches.chunks(batch_size))
                .map(|batch| workout.update(&mut session.decay, batch, self.plain_update()));
            let sum = losses.sum::<Result<f32, _>>();
            workout.finish(session);
            Ok(sum? / batches_per_step as f32)
        })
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
        self.practise_in(Order::OutputsTogether, session, samples, practice)
    }

    fn practise_like(
        &self,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
        practice: Practice,
    ) -> Result<(), TrainError> {
        self.practise_in(Order::Fastest, session, samples, practice)
    }
}

impl SimpleMlpTrainer {
    fn plain_update(&self) -> Update {
        Update {
            learning_rate: self.config.learning_rate,
            pull: 0.0,
            focus: 0.0,
        }
    }

    fn practise_in(
        &self,
        order: Order,
        session: &mut TrainingSession,
        samples: &[EncodedSample],
        practice: Practice,
    ) -> Result<(), TrainError> {
        if samples.is_empty() {
            return Err(TrainError::NoData);
        }
        let samples: Vec<_> = samples.iter().collect();
        behind_pieces(session, &samples, |session, samples| {
            let mut workout = Workout::new(session, samples.iter().copied(), order);
            let mut batch = vec![0; self.config.batch_size];
            let Practice { updates, .. } = practice;
            let modesty = practice.modesty / samples.len() as f32;
            let focus = practice.focus / samples.len() as f32;
            // The loss of late, or 1 where a loss says by itself how likely the labels are.
            let mut noise = 1.0;
            for update in 0..updates {
                // Full speed for the first half, then slower and slower.
                let left = (updates - update) as f32 / updates as f32;
                batch.fill_with(|| session.rng.below(samples.len()));
                let step = Update {
                    learning_rate: practice.learning_rate * (2.0 * left).clamp(0.02, 1.0),
                    pull: modesty * noise,
                    focus,
                };
                let loss = workout.update(&mut session.decay, &batch, step);
                if loss.is_err() {
                    workout.finish(session);
                }
                let loss = loss?;
                if session.weights.activation == Activation::Identity {
                    noise = if update == 0 {
                        loss
                    } else {
                        0.95 * noise + 0.05 * loss
                    };
                }
            }
            workout.finish(session);
            Ok(())
        })
    }
}

/// Lets a network learn that sees its inputs cut into pieces. The pieces stay, so all that learns is the
/// ordinary network behind them.
fn behind_pieces<T>(
    session: &mut TrainingSession,
    samples: &[&EncodedSample],
    train: impl FnOnce(&mut TrainingSession, &[&EncodedSample]) -> T,
) -> T {
    let Some((pieces, network)) = Pieces::split_off(&session.weights) else {
        return train(session, samples);
    };
    let cut = |sample: &&EncodedSample| EncodedSample {
        input: pieces.cut(&sample.input),
        target: sample.target.clone(),
        stakes: sample.stakes.clone(),
        origin: sample.origin,
    };
    let samples: Vec<_> = samples.iter().map(cut).collect();
    session.weights = network;
    let fixed = pieces.param_count();
    session.first_moment.drain(..fixed);
    session.second_moment.drain(..fixed);
    let result = train(session, &samples.iter().collect::<Vec<_>>());
    session.weights = pieces.put_before(&session.weights);
    for moment in [&mut session.first_moment, &mut session.second_moment] {
        moment.splice(0..0, std::iter::repeat_n(0.0, fixed));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{RawSample, Stake};
    use nemalite::domain::{Asked, Feature, Hidden, SpecHash};

    const INPUTS: &[Feature] = &[Feature::real("a"), Feature::real("b"), Feature::real("c")];
    const FLAGS: &[Feature] = &[Feature::flag("x"), Feature::flag("y")];
    const NUMBER: &[Feature] = &[Feature::real("x")];
    /// Of the weights in the test about them.
    const CHECKSUMS: [&str; 7] = [
        "df39fdba d5ac7067 e4b34373 4723a4d6 beb04af8 86ecf4a3 adbc1e96 8afdc5da 5e4b58e7",
        "ec85602b 7d44766b 23f41e4f eb0eefd9 b564edfc 78e95939 31beb66d 8a31957f 2f438642",
        "1a737044 fe9fc5b0 a0d7b951 868d0f1d c726e324 ee63f90c ffe2104a 77de5b85 16a12ea5",
        "6705f16a 92425713 7cdb20fc 521f4ba7 0bb0e413 1dc93a5d 2a1cbaf5 1ede49f4 c9dce139",
        "4a8f7eeb 65083dfe e18c85cb ddd15afa 21babc08 bd8a4f31 7dafcbfa cebf04d7 68a5ae0c",
        "7c4ea722 bb5b76dd 60b3a2af e5d1207f 21a8f0ec 4bfb6b5d c9519491 78620828 537e415a",
        "03f86ea4 aa3abf02 44571323 c468a613 21d853c2 c748b45a 5439848d 84270125 fdb698b6",
    ];

    fn spec(activation: Activation, outputs: &'static [Feature]) -> FunctionSpec {
        FunctionSpec {
            hash: SpecHash::from_raw(1),
            name: "f",
            module: "tests",
            behavior: "",
            inputs: INPUTS,
            outputs,
            activation,
            asked: Asked::Values,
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
        let mean_loss = |weights: &WeightArtifact| {
            let losses = crate::domain::losses(weights, samples);
            losses.iter().map(|&loss| f64::from(loss)).sum::<f64>() / samples.len() as f64
        };
        let session = TrainingSession::new(weights.clone(), Rng::seeded(1));
        let gradients = [
            Order::OutputByOutput,
            Order::OutputsTogether,
            Order::Fastest,
        ]
        .map(|order| {
            let mut workout = Workout::new(&session, samples.iter(), order);
            let batch: Vec<_> = (0..samples.len()).collect();
            let standstill = Update {
                learning_rate: 0.0,
                pull: 0.0,
                focus: 0.0,
            };
            workout.update(&mut [1.0; 2], &batch, standstill).unwrap();
            workout.gradient(samples.len())
        });
        for i in 0..weights.params.len() {
            // Small enough not to step across the kink of a ReLU for the samples used here.
            const H: f32 = 1e-3;
            let (mut up, mut down) = (weights.clone(), weights.clone());
            up.params[i] += H;
            down.params[i] -= H;
            let numerical = ((mean_loss(&up) - mean_loss(&down)) / (2.0 * H as f64)) as f32;
            for gradient in &gradients {
                assert!(
                    (numerical - gradient[i]).abs() < 3e-4,
                    "parameter {i}: numerical {numerical}, backpropagation {}",
                    gradient[i]
                );
            }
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

    /// Whoever has labels gets the weights that everybody else gets, in every version. So how training works
    /// may change, and what comes out may not.
    #[test]
    fn weights_stay_the_same_to_the_last_bit() {
        const MANY: &[Feature] = &[Feature::real("x"); 11];
        let mut rng = Rng::seeded(6);
        let mut checksums = Vec::new();
        for (inputs, hidden) in [
            (INPUTS, &[5][..]),
            (INPUTS, &[16]),
            (MANY, &[8]),
            (MANY, &[19]),
            (MANY, &[70]),
            (INPUTS, &[5, 4]),
            (MANY, &[9, 16, 3]),
        ] {
            for (activation, outputs) in [
                (Activation::Sigmoid, &FLAGS[..1]),
                (Activation::Sigmoid, FLAGS),
                (Activation::Identity, NUMBER),
            ] {
                let spec = FunctionSpec {
                    inputs,
                    ..spec(activation, outputs)
                };
                // Not a multiple of the batch size, and something is at stake with some of them.
                let samples: Vec<_> = (0..75)
                    .map(|i| {
                        let input: Vec<_> = inputs.iter().map(|_| rng.between(-1.0, 1.0)).collect();
                        let target = |output: usize| match activation {
                            Activation::Sigmoid => f32::from(u8::from(input[output] > input[2])),
                            Activation::Identity => input[0] * input[2],
                        };
                        let target: Vec<_> = (0..outputs.len()).map(target).collect();
                        let mut sample = RawSample::new(input, target).encode(&spec).unwrap();
                        if i % 3 == 0 {
                            let stake = |_| Stake {
                                weight: rng.between(0.2, 3.0),
                                lean: rng.between(-1.0, 1.0),
                            };
                            sample.stakes = (0..outputs.len()).map(stake).collect();
                        }
                        sample
                    })
                    .collect();
                let trainer = SimpleMlpTrainer {
                    config: TrainerConfig {
                        max_epochs: 9,
                        ..TrainerConfig::default()
                    },
                };
                let mut session =
                    TrainingSession::new(weights_in(&spec, hidden, 7), Rng::seeded(8));
                let mut checksum = |session: &TrainingSession, loss: f32| {
                    let moments = (session.first_moment.iter()).chain(&session.second_moment);
                    let numbers = session.weights.params.iter().chain(moments).chain([&loss]);
                    let bytes = numbers.flat_map(|number| number.to_bits().to_le_bytes());
                    checksums.push(bytes.fold(0x811c_9dc5_u32, |hash, byte| {
                        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
                    }));
                };
                let loss = trainer.fit(&mut session, &samples).unwrap();
                checksum(&session, loss);
                let loss = trainer.step(&mut session, &samples).unwrap();
                trainer.practise(&mut session, &samples, 40).unwrap();
                checksum(&session, loss);
                let practice = Practice {
                    updates: 40,
                    learning_rate: 0.02,
                    modesty: 0.09,
                    focus: 0.3,
                };
                trainer
                    .practise_like(&mut session, &samples, practice)
                    .unwrap();
                checksum(&session, 0.0);
            }
        }
        let checksums: Vec<_> = checksums.iter().map(|one| format!("{one:08x}")).collect();
        let lines: Vec<_> = checksums.chunks(9).map(|line| line.join(" ")).collect();
        assert_eq!(lines, CHECKSUMS);
    }

    /// Everything that learns gives what the network behind the pieces would have learned by itself.
    #[test]
    fn pieces_stay_and_the_network_behind_them_learns() {
        let spec = spec(Activation::Identity, NUMBER);
        let samples = noisy_differences(&spec, 60);
        let pieces = Pieces::of(&spec, &samples, 3).unwrap();
        let cut = pieces.cut_all(&samples);
        let network = WeightArtifact {
            shape: Shape::deep(9, &[5, 4], 1),
            ..weights_in(&spec, &[5, 4], 1)
        };
        let mut rng = Rng::seeded(2);
        let params = (0..network.shape.param_count()).map(|_| rng.between(-1.0, 1.0));
        let network = WeightArtifact {
            params: params.collect(),
            ..network
        };
        let trainer = SimpleMlpTrainer::default();
        let train = |weights: &WeightArtifact, samples: &[EncodedSample]| {
            let mut session = TrainingSession::new(weights.clone(), Rng::seeded(3));
            trainer.step(&mut session, samples).unwrap();
            trainer.practise(&mut session, samples, 20).unwrap();
            trainer.step(&mut session, samples).unwrap();
            trainer.fit(&mut session, samples).unwrap();
            session.weights
        };
        let whole = train(&pieces.put_before(&network), &samples);
        assert_eq!(whole, pieces.put_before(&train(&network, &cut)));
        assert_ne!(whole, pieces.put_before(&network));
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
            origin: 0,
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
                    origin: 0,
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
                    .practise_in(Order::OutputsTogether, &mut slow, &samples, practice)
                    .unwrap();
            }
            for (a, b) in fast.weights.params.iter().zip(&slow.weights.params) {
                assert!((a - b).abs() < 1e-3, "{a} and {b} with {neurons:?} neurons");
            }
        }
    }
}
