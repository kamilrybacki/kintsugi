use std::fmt;

use nemalite::WeightArtifact;
use nemalite::domain::{MAX_HIDDEN_LAYERS, Shape};

use super::{EncodedSample, Layers, Rng, losses};

/// Samples to look at when deciding which neuron does the least.
const PROBES: usize = 256;
/// Neurons that are computed side by side at least, see `nemalite::inference::Packed`.
const GROUP: usize = 4;
/// Inputs of a layer from which on it pays to fill up a group, and neurons that it has to have. Below
/// that, two or three neurons on their own are as fast.
const WORTH_FILLING: (usize, usize) = (8, 7);

/// One small change to a network. Layers count from zero, starting at the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutation {
    /// Some new neurons, placed where the network is wrong.
    Grow { layer: usize, neurons: usize },
    /// Some neurons become two each.
    Split { layer: usize, neurons: usize },
    /// The neurons that do the least go.
    Cut { layer: usize, neurons: usize },
    /// A new layer behind another one.
    Deepen { after: usize },
    /// The shape stays. The network only gets to practise more.
    Practise,
}

impl Mutation {
    /// Any change that a network of this shape can take. About half of them make a layer wider, and
    /// one in five each makes the network deeper or smaller.
    pub fn draw(shape: Shape, max_width: usize, rng: &mut Rng) -> Self {
        let depth = shape.hidden_layers().len();
        let layer = rng.below(depth);
        let width = shape.hidden_layers()[layer];
        let room = max_width.saturating_sub(width);
        let dice = rng.below(100);
        match dice {
            0..50 if room > 0 => {
                // At most twice as many as before.
                let neurons = (1 + rng.below(1 + width.min(7))).min(room);
                if dice < 15 {
                    Self::Split { layer, neurons }
                } else {
                    Self::Grow { layer, neurons }
                }
            }
            50..70 if depth < MAX_HIDDEN_LAYERS => Self::Deepen { after: layer },
            50..90 if width > 1 => Self::cut(shape, layer, 3, rng),
            _ => Self::Practise,
        }
    }

    /// Takes away some neurons of a layer that has at least two, at most one in `share`.
    pub fn cut(shape: Shape, layer: usize, share: usize, rng: &mut Rng) -> Self {
        let most = (shape.hidden_layers()[layer] / share).max(1);
        Self::Cut {
            layer,
            neurons: 1 + rng.below(most),
        }
    }

    /// Fills up the groups in which neurons are computed, if two or three are left over in a layer. Each of
    /// them would take almost as long as a whole group: 21 ns for 10 neurons with 12 inputs, and 15 ns for
    /// 12 neurons.
    pub fn fill(shape: Shape) -> impl Iterator<Item = Self> {
        let layers: Vec<_> = (shape.widths().zip(shape.hidden_layers().iter().copied()))
            .enumerate()
            .collect();
        let (inputs, neurons) = WORTH_FILLING;
        (layers.into_iter())
            .filter(move |(_, (before, width))| {
                *before >= inputs && *width >= neurons && *width % GROUP >= 2
            })
            .map(|(layer, (_, width))| Self::Grow {
                layer,
                neurons: GROUP - width % GROUP,
            })
    }

    /// Changes a network that has learned from `samples`.
    pub fn apply(
        self,
        weights: &WeightArtifact,
        samples: &[EncodedSample],
        rng: &mut Rng,
    ) -> WeightArtifact {
        let mut layers = Layers::from(weights);
        match self {
            Self::Grow { layer, neurons } => {
                let losses = losses(weights, samples);
                for _ in 0..neurons {
                    let mistake = mistake(&losses, rng).map(|i| samples[i].input.as_slice());
                    layers.add_neuron(layer, mistake, rng);
                }
            }
            Self::Split { layer, neurons } => {
                for _ in 0..neurons {
                    let neuron = rng.below(layers.widths()[layer]);
                    layers.split_neuron(layer, neuron, rng);
                }
            }
            Self::Cut { layer, neurons } => {
                let probes = &samples[..samples.len().min(PROBES)];
                for _ in 0..neurons {
                    let (neuron, usual) = layers.quietest(layer, probes);
                    layers.remove_neuron(layer, neuron, usual);
                }
            }
            Self::Deepen { after } => layers.add_layer(after),
            Self::Practise => {}
        }
        layers.into()
    }
}

/// Draws the position of a sample. The more a network gets one wrong, the more likely it is.
fn mistake(losses: &[f32], rng: &mut Rng) -> Option<usize> {
    let total: f64 = losses.iter().copied().map(f64::from).sum();
    let mut left = f64::from(rng.unit()) * total;
    losses.iter().position(|&loss| {
        left -= f64::from(loss);
        left <= 0.0
    })
}

impl fmt::Display for Mutation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = |neurons| match neurons {
            1 => "1 neuron".to_owned(),
            more => format!("{more} neurons"),
        };
        match *self {
            Self::Grow { layer, neurons } => {
                write!(f, "{} more in layer {}", count(neurons), layer + 1)
            }
            Self::Split { layer, neurons } => {
                write!(f, "{} split in layer {}", count(neurons), layer + 1)
            }
            Self::Cut { layer, neurons } => {
                write!(f, "{} fewer in layer {}", count(neurons), layer + 1)
            }
            Self::Deepen { after } => write!(f, "a new layer after layer {}", after + 1),
            Self::Practise => write!(f, "more practice"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::SAMPLE_SPEC;

    #[test]
    fn no_group_is_left_half_empty() {
        for (inputs, hidden, filled) in [
            (12, &[10][..], &[12][..]),
            (8, &[7], &[8]),
            (12, &[14, 11, 3], &[16, 12, 3]),
            // One more takes hardly any time, and small layers and those with few inputs are fast anyway.
            (12, &[9], &[9]),
            (12, &[6], &[6]),
            (4, &[10], &[10]),
            (12, &[16], &[16]),
        ] {
            let mut widths = hidden.to_vec();
            for mutation in Mutation::fill(Shape::deep(inputs, hidden, 1)) {
                let Mutation::Grow { layer, neurons } = mutation else {
                    panic!("{mutation}");
                };
                widths[layer] += neurons;
            }
            assert_eq!(widths, filled);
        }
    }

    #[test]
    fn every_mutation_gives_the_shape_it_promises() {
        let mut rng = Rng::seeded(1);
        let samples: Vec<_> = (0..20)
            .map(|_| EncodedSample {
                input: vec![rng.between(-1.0, 1.0), rng.between(-1.0, 1.0)],
                target: vec![1.0],
                stakes: vec![],
                origin: 0,
            })
            .collect();
        let mut seen = [false; 5];
        for hidden in [&[1][..], &[4], &[3, 6], &[2, 1, 8]] {
            let mut weights = WeightArtifact::zeroed_in(&SAMPLE_SPEC, Shape::deep(2, hidden, 1));
            weights.params.fill_with(|| rng.between(-1.0, 1.0));
            for _ in 0..200 {
                let mutation = Mutation::draw(weights.shape, 8, &mut rng);
                let mut expected = hidden.to_vec();
                let kind = match mutation {
                    Mutation::Grow { layer, neurons } => {
                        expected[layer] += neurons;
                        0
                    }
                    Mutation::Split { layer, neurons } => {
                        expected[layer] += neurons;
                        1
                    }
                    Mutation::Cut { layer, neurons } => {
                        expected[layer] -= neurons;
                        2
                    }
                    Mutation::Deepen { after } => {
                        expected.insert(after, hidden[after]);
                        3
                    }
                    Mutation::Practise => 4,
                };
                seen[kind] = true;
                let changed = mutation.apply(&weights, &samples, &mut rng);
                assert_eq!(changed.shape.hidden_layers(), expected, "{mutation}");
                assert!(expected.iter().all(|width| (1..=8).contains(width)));
            }
        }
        assert_eq!(seen, [true; 5]);
    }

    #[test]
    fn mistakes_are_drawn_by_how_bad_they_are() {
        let mut rng = Rng::seeded(1);
        let mut counts = [0; 3];
        for _ in 0..1000 {
            counts[mistake(&[0.1, 0.0, 0.9], &mut rng).unwrap()] += 1;
        }
        assert!(
            counts[0] > 60 && counts[1] == 0 && counts[2] > 800,
            "{counts:?}"
        );
        assert_eq!(mistake(&[], &mut rng), None);
    }
}
