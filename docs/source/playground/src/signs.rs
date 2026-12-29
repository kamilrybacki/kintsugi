//! Visitors draw signs and say which is which. After one or two drawings of each, the network tells
//! them apart.
//!
//! It sees 8 by 8 pixels. Every drawing counts nine times, turned and squeezed a little, because
//! nobody draws the same sign twice. A few scribbles teach it that not everything is one of the signs.

use std::cell::RefCell;

use compiler::adapters::{BoundProver, LocalEvalRunner, SimpleMlpTrainer};
use compiler::domain::{LabelSet, RawSample, Task};
use compiler::services::{BuildConfig, Builder};
use nemalite::domain::{Activation, RawCase};
use nemalite::{EvalCase, Feature, FeatureDecode, FeatureEncode, WeightArtifact, encoding};
use worm::dish::Chance;

const SIDE: usize = 8;
const PIXELS: usize = SIDE * SIDE;
const SIGNS: usize = 3;
const HIDDEN: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drawing([f32; PIXELS]);

impl FeatureEncode for Drawing {
    const FEATURES: &'static [Feature] = &[Feature::range("ink", 0.0, 1.0); PIXELS];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&self.0);
    }
}

/// One of the signs, or none of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sign(Option<usize>);

impl FeatureEncode for Sign {
    const FEATURES: &'static [Feature] = &[Feature::flag("sign"); SIGNS];

    fn write(&self, out: &mut [f32]) {
        for (index, slot) in out.iter_mut().enumerate() {
            *slot = f32::from(self.0 == Some(index));
        }
    }
}

impl FeatureDecode for Sign {
    const ACTIVATION: Activation = Activation::Sigmoid;

    fn read(out: &[f32]) -> Self {
        let best = (0..SIGNS).max_by(|&a, &b| out[a].total_cmp(&out[b]));
        Self(best.filter(|&best| out[best] > 0.5))
    }
}

#[nemalite::nematic_fn(
    behavior = "Tells which of the signs a drawing shows, if any.",
    eval_suite = [drawn],
    hidden = 16
)]
pub fn which(drawing: Drawing) -> Sign;

fn drawn() -> Vec<EvalCase<Drawing, Sign>> {
    Vec::new()
}

/// A point, and whether the pen has just come down there.
type Point = [f32; 3];

/// Cosine and sine of the turns, and how much the width changes.
const VARIANTS: [([f32; 2], f32); 9] = [
    ([1.0, 0.0], 1.0),
    ([0.991, 0.131], 1.0),
    ([0.991, -0.131], 1.0),
    ([0.966, 0.259], 1.0),
    ([0.966, -0.259], 1.0),
    ([1.0, 0.0], 1.2),
    ([1.0, 0.0], 0.83),
    ([0.991, 0.131], 1.15),
    ([0.991, -0.131], 0.87),
];

/// Scales a drawing to the picture, wherever and however large it was, and counts the ink.
fn look(points: &[Point], ([cos, sin], stretch): ([f32; 2], f32)) -> Drawing {
    /// Dots per side while drawing, and the width of the pen in dots.
    const FINE: usize = 32;
    const PEN: f32 = 4.0;

    let turned: Vec<Point> = points
        .iter()
        .map(|&[x, y, down]| [stretch * (cos * x - sin * y), sin * x + cos * y, down])
        .collect();
    let reach = |axis: usize| {
        let values = turned.iter().map(|point| point[axis]);
        let (low, high) = (
            values.clone().fold(f32::MAX, f32::min),
            values.fold(f32::MIN, f32::max),
        );
        ((low + high) / 2.0, high - low)
    };
    let ((x, wide), (y, high)) = (reach(0), reach(1));
    // A dot stays a dot.
    let scale = (FINE as f32 - PEN) / wide.max(high).max(0.08);
    let place = |point: &Point| {
        [(point[0] - x) * scale, (point[1] - y) * scale].map(|value| value + FINE as f32 / 2.0)
    };

    let mut ink = [0.0; PIXELS];
    let mut dots = [false; FINE * FINE];
    for (index, point) in turned.iter().enumerate() {
        let to = place(point);
        let from = match index > 0 && point[2] == 0.0 {
            true => place(&turned[index - 1]),
            false => to,
        };
        // Only the dots around this piece of the line.
        let span = |axis: usize| {
            let (low, high) = (from[axis].min(to[axis]), from[axis].max(to[axis]));
            (low - PEN).max(0.0) as usize..((high + PEN) as usize).min(FINE)
        };
        for row in span(1) {
            for column in span(0) {
                let dot = [column as f32 + 0.5, row as f32 + 0.5];
                let way = [to[0] - from[0], to[1] - from[1]];
                let length = way[0] * way[0] + way[1] * way[1];
                let along = (dot[0] - from[0]) * way[0] + (dot[1] - from[1]) * way[1];
                let share = if length > 0.0 {
                    (along / length).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let gap = [0, 1].map(|axis| dot[axis] - from[axis] - share * way[axis]);
                if gap[0] * gap[0] + gap[1] * gap[1] <= PEN * PEN / 4.0 {
                    dots[row * FINE + column] = true;
                }
            }
        }
    }
    const BLOCK: usize = FINE / SIDE;
    for (index, _) in dots.iter().enumerate().filter(|(_, dot)| **dot) {
        let (row, column) = (index / FINE, index % FINE);
        ink[row / BLOCK * SIDE + column / BLOCK] += 1.0 / (BLOCK * BLOCK) as f32;
    }
    Drawing(ink)
}

/// Things that are none of the signs, whatever the signs are.
fn scribbles() -> Vec<Drawing> {
    let mut chance = Chance(11);
    let mut scribble = || {
        let corners = 3 + (chance.unit() * 5.0) as usize;
        let points: Vec<Point> = (0..corners)
            .map(|index| [chance.unit(), chance.unit(), f32::from(index == 0)])
            .collect();
        look(&points, VARIANTS[0])
    };
    (0..24).map(|_| scribble()).collect()
}

struct Lesson {
    drawings: Vec<Drawing>,
    sign: usize,
}

#[derive(Default)]
struct School {
    lessons: Vec<Lesson>,
    weights: Option<WeightArtifact>,
}

impl School {
    fn keep(&mut self, points: &[Point], sign: usize) {
        let drawings = VARIANTS.map(|variant| look(points, variant)).to_vec();
        self.lessons.push(Lesson { drawings, sign });
    }

    /// Trains on everything drawn so far. Every drawing is an eval case as well, so weights that
    /// misread one of them are refused.
    fn learn(&mut self) -> bool {
        let spec = which::unfreeze().task().spec;
        let sample = |drawing: &Drawing, sign: Sign| {
            RawSample::new(encoding::natural(drawing), encoding::natural(&sign))
        };
        let mut labels = LabelSet::default();
        for lesson in &self.lessons {
            for drawing in &lesson.drawings {
                labels.insert(sample(drawing, Sign(Some(lesson.sign))));
            }
        }
        if labels.is_empty() {
            self.weights = None;
            return false;
        }
        for scribble in scribbles() {
            labels.insert(sample(&scribble, Sign(None)));
        }
        let suite = self.lessons.iter().map(|lesson| RawCase {
            input: encoding::natural(&lesson.drawings[0]),
            expected: encoding::natural(&Sign(Some(lesson.sign))),
        });
        let Ok(task) = Task::new(spec, suite, []) else {
            return false;
        };
        let builder = Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        };
        match builder.build(&task, &labels) {
            Ok(weights) => self.weights = Some(weights),
            // Two drawings that contradict each other. The old weights stay.
            Err(_) => return false,
        }
        true
    }

    fn outputs(&self, drawing: &Drawing) -> [f32; SIGNS] {
        let (mut input, mut hidden, mut output) = ([0.0; PIXELS], [0.0; HIDDEN], [0.0; SIGNS]);
        if let Some(weights) = &self.weights {
            encoding::encode(drawing, &mut input);
            weights.network().forward(&input, &mut hidden, &mut output);
        }
        output
    }
}

const MAX_POINTS: usize = 2000;

struct Desk {
    school: School,
    ink: Vec<Point>,
    seen: Drawing,
    outputs: [f32; SIGNS],
}

thread_local! {
    static DESK: RefCell<Desk> = RefCell::new(Desk {
        school: School::default(),
        ink: vec![[0.0; 3]; MAX_POINTS],
        seen: Drawing([0.0; PIXELS]),
        outputs: [0.0; SIGNS],
    });
}

/// Where the page writes what is drawn, three numbers per point: where it is, from 0 to 1, and 1 if
/// the pen has just come down there.
#[unsafe(no_mangle)]
pub extern "C" fn signs_ink() -> *mut f32 {
    DESK.with_borrow_mut(|desk| desk.ink.as_mut_ptr().cast())
}

/// The 64 pixels that the network gets to see of the first `count` points.
#[unsafe(no_mangle)]
pub extern "C" fn signs_look(count: usize) -> *const f32 {
    DESK.with_borrow_mut(|desk| {
        desk.seen = look(&desk.ink[..count.min(MAX_POINTS)], VARIANTS[0]);
        desk.seen.0.as_ptr()
    })
}

/// How sure the network is about each sign.
#[unsafe(no_mangle)]
pub extern "C" fn signs_read() -> *const f32 {
    DESK.with_borrow_mut(|desk| {
        desk.outputs = desk.school.outputs(&desk.seen);
        desk.outputs.as_ptr()
    })
}

/// Remembers the first `count` points as a drawing of this sign.
#[unsafe(no_mangle)]
pub extern "C" fn signs_keep(count: usize, sign: usize) {
    DESK.with_borrow_mut(|desk| {
        (desk.school).keep(&desk.ink[..count.min(MAX_POINTS)], sign.min(SIGNS - 1));
    });
}

/// Forgets one drawing.
#[unsafe(no_mangle)]
pub extern "C" fn signs_forget(index: usize) {
    DESK.with_borrow_mut(|desk| {
        if index < desk.school.lessons.len() {
            desk.school.lessons.remove(index);
        }
    });
}

/// Trains. The result is false if there is nothing to learn from, or if drawings contradict each
/// other.
#[unsafe(no_mangle)]
pub extern "C" fn signs_learn() -> bool {
    DESK.with_borrow_mut(|desk| desk.school.learn())
}

/// Size of the weights in bytes.
#[unsafe(no_mangle)]
pub extern "C" fn signs_bytes() -> usize {
    DESK.with_borrow(|desk| {
        (desk.school.weights.as_ref()).map_or(0, |weights| weights.to_bytes().len())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sign as somebody with an unsteady hand would draw it.
    fn drawn(chance: &mut Chance, sign: &str) -> Vec<Point> {
        let mut around = |spread: f32| spread * (2.0 * chance.unit() - 1.0);
        let (turn, wide, high) = (around(0.22), 1.0 + around(0.25), 1.0 + around(0.25));
        let start = around(3.0);
        let lines: Vec<Vec<[f32; 2]>> = match sign {
            "ring" => vec![
                (0..=30)
                    .map(|i| (start + i as f32 / 30.0 * 6.1).sin_cos())
                    .map(|(y, x)| [x, y])
                    .collect(),
            ],
            "cross" => vec![
                vec![[-1.0, -1.0], [1.0, 1.0]],
                vec![[1.0, -1.0], [-1.0, 1.0]],
            ],
            "wave" => vec![
                (0..=30)
                    .map(|i| i as f32 / 30.0)
                    .map(|t| [2.0 * t - 1.0, 0.45 * (t * 9.4).sin()])
                    .collect(),
            ],
            "tick" => vec![vec![[-0.8, 0.1], [-0.2, 0.8], [0.9, -0.9]]],
            "square" => vec![vec![
                [-1.0, -1.0],
                [1.0, -1.0],
                [1.0, 1.0],
                [-1.0, 1.0],
                [-1.0, -1.0],
            ]],
            "star" => vec![
                vec![[0.0, -1.0], [0.0, 1.0]],
                vec![[-1.0, -0.4], [1.0, 0.4]],
                vec![[1.0, -0.4], [-1.0, 0.4]],
            ],
            "seven" => vec![
                vec![[-0.6, -1.0], [0.6, -1.0], [-0.2, 1.0]],
                vec![[-0.4, 0.0], [0.5, 0.0]],
            ],
            "arrow" => vec![
                vec![[-1.0, 0.0], [1.0, 0.0]],
                vec![[0.4, -0.6], [1.0, 0.0], [0.4, 0.6]],
            ],
            _ => unreachable!(),
        };
        let mut points = Vec::new();
        for line in lines {
            for (index, [x, y]) in line.into_iter().enumerate() {
                let (sin, cos) = turn.sin_cos();
                let (x, y) = (wide * x + around(0.07), high * y + around(0.07));
                points.push([
                    0.5 + 0.2 * (cos * x - sin * y),
                    0.5 + 0.2 * (sin * x + cos * y),
                    f32::from(index == 0),
                ]);
            }
        }
        points
    }

    /// The share of new drawings that it reads correctly after `lessons` drawings of each sign.
    fn exam(signs: [&str; SIGNS], lessons: usize) -> f32 {
        let mut chance = Chance(5);
        let mut school = School::default();
        for _ in 0..lessons {
            for (index, sign) in signs.iter().enumerate() {
                school.keep(&drawn(&mut chance, sign), index);
            }
        }
        assert!(school.learn());
        let mut right = 0;
        for _ in 0..100 {
            for (index, sign) in signs.iter().enumerate() {
                let drawing = look(&drawn(&mut chance, sign), VARIANTS[0]);
                right += usize::from(Sign::read(&school.outputs(&drawing)) == Sign(Some(index)));
            }
        }
        right as f32 / 300.0
    }

    #[test]
    fn two_drawings_of_each_are_enough() {
        for signs in [
            ["ring", "cross", "wave"],
            ["tick", "square", "star"],
            ["seven", "arrow", "ring"],
        ] {
            let [one, two, four] = [1, 2, 4].map(|lessons| exam(signs, lessons));
            println!("{signs:?} {one} {two} {four}");
            assert!(two > 0.9, "{signs:?}: {two}");
        }
    }

    #[test]
    fn scribbles_are_none_of_them() {
        let mut chance = Chance(5);
        let mut school = School::default();
        for _ in 0..2 {
            for (index, sign) in ["ring", "cross", "wave"].iter().enumerate() {
                school.keep(&drawn(&mut chance, sign), index);
            }
        }
        assert!(school.learn());
        let mut fooled = 0;
        for _ in 0..200 {
            let points: Vec<Point> = (0..6)
                .map(|index| [chance.unit(), chance.unit(), f32::from(index == 0)])
                .collect();
            let outputs = school.outputs(&look(&points, VARIANTS[0]));
            fooled += usize::from(Sign::read(&outputs) != Sign(None));
        }
        println!("{fooled} of 200 scribbles taken for a sign");
        assert!(fooled < 40, "{fooled}");
    }

    #[test]
    fn size_and_place_do_not_matter() {
        let small = [[0.1, 0.1, 1.0], [0.2, 0.2, 0.0]];
        let large = [[0.1, 0.3, 1.0], [0.7, 0.9, 0.0]];
        let [small, large] = [small, large].map(|points| look(&points, VARIANTS[0]));
        for (a, b) in small.0.iter().zip(large.0) {
            assert!((a - b).abs() < 0.1);
        }
    }
}
