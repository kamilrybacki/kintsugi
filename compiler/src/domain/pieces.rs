use nemalite::WeightArtifact;
use nemalite::domain::{Feature, FeatureKind, FunctionSpec, PIECE};

use super::{Cut, EncodedSample};

/// Where the inputs of a network are cut into pieces, see
/// [`Shape::pieces`](nemalite::domain::Shape::pieces).
///
/// They begin and end where the values lie: every piece of an input has about as many of them. That's good
/// enough for whatever goes up and down slowly. Where the answer jumps from one value to the next, trees know
/// better, see [`with_cuts`](Self::with_cuts). All pieces stay where they are while the network behind them
/// learns.
#[derive(Clone, Debug, PartialEq)]
pub struct Pieces {
    inputs: usize,
    pieces: Vec<Piece>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Piece {
    input: usize,
    begin: f32,
    steepness: f32,
}

impl Pieces {
    /// Cuts every number into at most this many pieces. A flag is a piece by itself, and what never
    /// changes isn't worth one. `None` if there is nothing to cut, because then the inputs are as good as
    /// they are.
    pub fn of(spec: &FunctionSpec, samples: &[EncodedSample], most: usize) -> Option<Self> {
        let last = samples.len().checked_sub(1)?;
        let mut pieces = Vec::new();
        for (input, feature) in spec.inputs.iter().enumerate() {
            if feature.kind == FeatureKind::Flag {
                pieces.push(Piece {
                    input,
                    begin: 0.0,
                    steepness: 1.0,
                });
                continue;
            }
            let mut values: Vec<_> = samples.iter().map(|one| one.input[input]).collect();
            values.sort_by(f32::total_cmp);
            let mut cuts: Vec<_> = (0..=most).map(|cut| values[last * cut / most]).collect();
            cuts.dedup();
            pieces.extend(cuts.windows(2).map(|ends| Piece {
                input,
                begin: ends[0],
                // Two values can be so close that a division would give infinity.
                steepness: (1.0 / (ends[1] - ends[0])).min(1e6),
            }));
        }
        let is_cut = pieces.windows(2).any(|two| two[0].input == two[1].input);
        is_cut.then_some(Self {
            inputs: spec.inputs.len(),
            pieces,
        })
    }

    /// One more piece for each of these cuts. It goes from 0 to 1 between two values that are next to each
    /// other, so a network can tell them apart however close they are.
    pub fn with_cuts(mut self, cuts: &[Cut]) -> Self {
        for cut in cuts {
            let piece = Piece {
                input: cut.input,
                begin: cut.from,
                steepness: (1.0 / (cut.to - cut.from)).min(1e6),
            };
            if !self.pieces.contains(&piece) {
                self.pieces.push(piece);
            }
        }
        self
    }

    /// Every input as one piece that is as long as its range. `None` if one of them has no range.
    pub(super) fn whole(spec: &FunctionSpec) -> Option<Self> {
        let piece = |(input, feature): (usize, &Feature)| match feature.kind {
            FeatureKind::Flag => Some(Piece {
                input,
                begin: 0.0,
                steepness: 1.0,
            }),
            FeatureKind::Range { .. } => Some(Piece {
                input,
                begin: -1.0,
                steepness: 0.5,
            }),
            FeatureKind::Real => None,
        };
        let pieces = spec.inputs.iter().enumerate().map(piece);
        Some(Self {
            inputs: spec.inputs.len(),
            pieces: pieces.collect::<Option<_>>()?,
        })
    }

    /// Where a piece from [`whole`](Self::whole) begins, and how long it is.
    pub(super) fn extents(&self) -> impl Iterator<Item = (f32, f32)> {
        let pieces = self.pieces.iter();
        pieces.map(|piece| (piece.begin, 1.0 / piece.steepness))
    }

    /// Adds a piece that is exactly 0 on one side of a value and rises to 1 on the other one, within this
    /// distance. Below the value if the distance is negative.
    pub(super) fn add_edge(&mut self, input: usize, value: f32, distance: f32) {
        self.pieces.push(Piece {
            input,
            begin: value,
            steepness: 1.0 / distance,
        });
    }

    /// The pieces of these weights and the network behind them. `None` if the inputs aren't cut.
    pub fn split_off(weights: &WeightArtifact) -> Option<(Self, WeightArtifact)> {
        let count = weights.shape.pieces;
        if count == 0 {
            return None;
        }
        let (cuts, params) = weights.params.split_at(PIECE * count);
        let pieces = (0..count).map(|at| Piece {
            input: cuts[at] as usize,
            begin: cuts[count + at],
            steepness: cuts[2 * count + at],
        });
        let pieces = Self {
            inputs: weights.shape.inputs,
            pieces: pieces.collect(),
        };
        let mut shape = weights.shape.with_pieces(0);
        shape.inputs = count;
        let network = WeightArtifact {
            shape,
            params: params.to_vec(),
            ..*weights
        };
        Some((pieces, network))
    }

    /// The other way round.
    pub fn put_before(&self, network: &WeightArtifact) -> WeightArtifact {
        let mut shape = network.shape;
        shape.inputs = self.inputs;
        let pieces = || self.pieces.iter();
        let cuts = (pieces().map(|piece| piece.input as f32))
            .chain(pieces().map(|piece| piece.begin))
            .chain(pieces().map(|piece| piece.steepness));
        WeightArtifact {
            shape: shape.with_pieces(self.pieces.len()),
            params: cuts.chain(network.params.iter().copied()).collect(),
            ..*network
        }
    }

    pub(super) fn len(&self) -> usize {
        self.pieces.len()
    }

    /// How many parameters they have.
    pub fn param_count(&self) -> usize {
        PIECE * self.pieces.len()
    }

    /// What the network behind them sees of an input. Has the same bits as in a finished program.
    pub fn cut(&self, input: &[f32]) -> Vec<f32> {
        let piece =
            |piece: &Piece| ((input[piece.input] - piece.begin) * piece.steepness).clamp(0.0, 1.0);
        self.pieces.iter().map(piece).collect()
    }

    pub fn cut_all(&self, samples: &[EncodedSample]) -> Vec<EncodedSample> {
        let cut = |sample: &EncodedSample| EncodedSample {
            input: self.cut(&sample.input),
            target: sample.target.clone(),
            stakes: sample.stakes.clone(),
            origin: sample.origin,
        };
        samples.iter().map(cut).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::domain::{InputSampler, RawSample, Rng, SAMPLE_SPEC as SPEC};
    use nemalite::domain::Shape;

    fn samples() -> Vec<EncodedSample> {
        let inputs = InputSampler::seeded(1).random(&SPEC, 101);
        let samples = inputs.into_iter().map(|input| RawSample::new(input, [0.0]));
        samples.map(|one| one.encode(&SPEC).unwrap()).collect()
    }

    #[test]
    fn a_cut_tells_neighbours_apart() {
        let cut = |from: f32, to: f32| Cut { input: 0, from, to };
        let pieces = Pieces::of(&SPEC, &samples(), 4).unwrap();
        let count = pieces.len();
        let cuts = [cut(0.25, 0.26), cut(-0.5, -0.5 + 1e-7), cut(0.25, 0.26)];
        let pieces = pieces.with_cuts(&cuts);
        // The third one is there already.
        assert_eq!(pieces.len(), count + 2);
        let seen = |value: f32| pieces.cut(&[value, 0.0])[count..].to_vec();
        assert_eq!(seen(-1.0), [0.0, 0.0]);
        assert_eq!(seen(-0.4), [0.0, 1.0]);
        assert_eq!(seen(0.25), [0.0, 1.0]);
        assert_eq!(seen(0.26), [1.0, 1.0]);
        assert!((seen(0.255)[0] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn numbers_are_cut_where_their_values_lie_and_flags_stay_whole() {
        let samples = samples();
        let pieces = Pieces::of(&SPEC, &samples, 4).unwrap();
        assert_eq!(
            pieces
                .pieces
                .iter()
                .map(|one| one.input)
                .collect::<Vec<_>>(),
            [0, 0, 0, 0, 1]
        );
        // Whatever the input, at most one piece of a number is neither 0 nor 1, and the share before it is 1.
        let mut in_first = 0;
        for sample in &samples {
            let seen = pieces.cut(&sample.input);
            assert!(
                seen[..4]
                    .windows(2)
                    .all(|two| two[1] == 0.0 || two[0] == 1.0),
                "{seen:?}"
            );
            assert_eq!(seen[4], sample.input[1]);
            in_first += usize::from(seen[0] < 1.0);
        }
        assert_eq!(in_first, 25);
    }

    #[test]
    fn what_never_changes_gets_no_piece() {
        const INPUTS: &[Feature] = &[
            Feature::real("still"),
            Feature::real("load"),
            Feature::flag("idle"),
        ];
        let spec = FunctionSpec {
            inputs: INPUTS,
            ..SPEC
        };
        let mut samples = samples();
        samples.iter_mut().for_each(|one| one.input.insert(0, 0.5));
        let pieces = Pieces::of(&spec, &samples, 2).unwrap();
        assert_eq!(
            pieces
                .pieces
                .iter()
                .map(|one| one.input)
                .collect::<Vec<_>>(),
            [1, 1, 2]
        );
        // Nothing is left to cut.
        samples.iter_mut().for_each(|one| one.input[1] = 0.5);
        assert_eq!(Pieces::of(&spec, &samples, 4), None);
        assert_eq!(Pieces::of(&spec, &[], 4), None);
    }

    #[test]
    fn the_network_behind_them_answers_the_same() {
        let samples = samples();
        let pieces = Pieces::of(&SPEC, &samples, 3).unwrap();
        let mut rng = Rng::seeded(4);
        let mut network = WeightArtifact::zeroed_in(&SPEC, Shape::deep(4, &[5, 3], 1));
        network.params.fill_with(|| rng.between(-1.0, 1.0));
        let whole = pieces.put_before(&network);
        assert_eq!(whole.shape.to_string(), "2 → 4 pieces → 5 → 3 → 1");
        assert_eq!(
            Pieces::split_off(&whole),
            Some((pieces.clone(), network.clone()))
        );
        assert_eq!(Pieces::split_off(&network), None);
        let logit = |weights: &WeightArtifact, input: &[f32]| {
            let (mut hidden, mut logit) = (vec![0.0; weights.shape.hidden], [0.0]);
            weights.network().logits(input, &mut hidden, &mut logit);
            logit[0].to_bits()
        };
        for sample in &samples {
            let cut = pieces.cut(&sample.input);
            assert_eq!(logit(&whole, &sample.input), logit(&network, &cut));
        }
    }
}
