//! What an atom sees around it, and what a network makes of that.

use nemalite::law::{Law, at_most};
use nemalite::{EvalCase, Feature, FeatureEncode, nematic_fn};

use crate::atoms::Atoms;

/// The twelve nearest neighbours of an atom. In a perfect crystal they form 66 pairs at angles of 60°, 90°,
/// 120° and 180°.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surroundings {
    /// Neighbours within 1.5 atom sizes.
    pub close: f32,
    /// How far the twelfth neighbour is away, compared with the first.
    pub stretch: f32,
    /// The gap between the twelfth and the thirteenth neighbour, compared with the first.
    pub gap: f32,
    /// Pairs on opposite sides of the atom, 6 in a crystal.
    pub opposite: f32,
    /// Pairs at a right angle, 12 in a crystal.
    pub square: f32,
    /// Pairs at angles that a crystal doesn't have, around 75°, 105° and 150°.
    pub odd: f32,
}

impl FeatureEncode for Surroundings {
    const FEATURES: &'static [Feature] = &[
        Feature::range("close", 0.0, 20.0),
        Feature::range("stretch", 1.0, 2.0),
        Feature::range("gap", 0.0, 0.5),
        Feature::range("opposite", 0.0, 10.0),
        Feature::range("square", 0.0, 20.0),
        Feature::range("odd", 0.0, 50.0),
    ];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&[
            self.close,
            self.stretch,
            self.gap,
            self.opposite,
            self.square,
            self.odd,
        ]);
    }
}

impl Surroundings {
    pub fn of(atoms: &Atoms, atom: usize) -> Self {
        let near = atoms.nearest(atom, 20);
        let (first, twelfth, next) = (near[0].0, near[11].0, near[12].0);
        let mut surroundings = Self {
            close: near.iter().filter(|(distance, _)| *distance < 1.5).count() as f32,
            stretch: tidy(twelfth / first),
            gap: tidy((next - twelfth) / first),
            opposite: 0.0,
            square: 0.0,
            odd: 0.0,
        };
        for a in 0..12 {
            for b in 0..a {
                let cosine: f64 = (0..3).map(|axis| near[a].1[axis] * near[b].1[axis]).sum();
                if cosine < -0.94 {
                    surroundings.opposite += 1.0;
                }
                if cosine.abs() < 0.17 {
                    surroundings.square += 1.0;
                }
                if (0.17..0.34).contains(&cosine.abs()) || (-0.94..-0.7).contains(&cosine) {
                    surroundings.odd += 1.0;
                }
            }
        }
        surroundings
    }
}

fn tidy(value: f64) -> f32 {
    ((value * 1000.0).round() / 1000.0) as f32
}

// docs:declaration
#[nematic_fn(
    behavior = "Whether an atom belongs to a crystal rather than to a liquid, \
                judging by the distances and angles of its nearest neighbours.",
    eval_suite = [textbook],
    always = [lonely_atoms_are_no_crystal],
    hidden = 8
)]
pub fn in_crystal(surroundings: Surroundings) -> bool;

/// A crystal without neighbours is no crystal.
fn lonely_atoms_are_no_crystal() -> Law<bool> {
    Law::when(at_most("close", 6.0)).returns(false)
}
// docs:end

pub fn textbook() -> Vec<EvalCase<Surroundings, bool>> {
    let perfect = Surroundings {
        close: 12.0,
        stretch: 1.05,
        gap: 0.35,
        opposite: 6.0,
        square: 12.0,
        odd: 1.0,
    };
    let disorder = Surroundings {
        close: 13.0,
        stretch: 1.55,
        gap: 0.02,
        opposite: 2.0,
        square: 10.0,
        odd: 22.0,
    };
    vec![
        EvalCase::new(perfect, true),
        EvalCase::new(disorder, false),
        EvalCase::new(
            Surroundings {
                close: 3.0,
                ..disorder
            },
            false,
        ),
    ]
}
