//! The program on the start page: visitors measure water, and Nemalite trains and proves a network
//! right in their browser.
//!
//! It is the same trainer and prover that runs in a terminal. The page talks to it through plain
//! numbers and shared memory, so there is no generated JavaScript in between.
//!
//! [`dish`], [`pole`] and [`crystal`] run examples of the repository with the weights that these are
//! frozen to, and [`signs`] learns what visitors draw. `../live.js` puts all of them on the page.
//!
//! ```sh
//! rustup target add wasm32-unknown-unknown
//! cargo build --release --target wasm32-unknown-unknown
//! cp target/wasm32-unknown-unknown/release/playground.wasm ../../playground.wasm
//! node check.mjs
//! ```

mod crystal;
mod dish;
mod function;
mod nature;
mod pole;
mod signs;

use std::cell::RefCell;

use compiler::adapters::{BoundProver, LeanProver, LocalEvalRunner, SimpleMlpTrainer};
use compiler::domain::{LabelSet, RawSample, Region, Rng, Task, TrainingSession};
use compiler::ports::{LawProver, ModelTrainer, Verdict};
use compiler::services::{BuildConfig, BuildError, Builder};
use nemalite::domain::{Condition, RawCase, RawLaw};
use nemalite::encoding::{self, natural};
use nemalite::{FeatureDecode, FunctionSpec, WeightArtifact};

pub use function::{Phase, Water, below_the_triple_point, spec};

/// One label takes three numbers: temperature, pressure, and the place of the answer in
/// [`Phase::ALL`].
const LABEL: usize = 3;
const MAX_LABELS: usize = 200;
/// Points per side of the map.
const SIDE: usize = 81;
const PHASES: usize = Phase::ALL.len();

/// The result of [`train`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Outcome {
    /// All labels are matched and the law, if there is one, is proven.
    Frozen = 0,
    /// The best network still gets something wrong, so it would not be frozen.
    NotReady = 1,
    Empty = 2,
}

struct Lab {
    labels: Vec<f32>,
    map: Vec<f32>,
    task: Option<Task>,
    weights: Option<WeightArtifact>,
    bytes: Vec<u8>,
    proof: String,
    counterexample: [f32; 2],
}

thread_local! {
    static LAB: RefCell<Lab> = RefCell::new(Lab {
        labels: vec![0.0; MAX_LABELS * LABEL],
        map: vec![0.0; PHASES * SIDE * SIDE],
        task: None,
        weights: None,
        bytes: Vec::new(),
        proof: String::new(),
        counterexample: [0.0; 2],
    });
}

fn water(label: &[f32]) -> Water {
    Water {
        temperature: label[0],
        pressure: label[1],
    }
}

/// Whether the law has something to say about this input.
fn is_below(input: &[f32], law: &RawLaw) -> bool {
    law.conditions.iter().all(|condition| match *condition {
        Condition::AtLeast(_, least) => input[0] >= least,
        Condition::AtMost(_, most) => input[1] <= most,
        _ => unreachable!("the law is about two numbers"),
    })
}

/// Builds a network from labels, exactly as `freeze()` would.
///
/// A label that contradicts the law is corrected first, because the law wins.
pub fn build(labels: &[f32], has_law: bool) -> (Outcome, Option<Task>, Option<WeightArtifact>) {
    let law = has_law.then(|| RawLaw::from(below_the_triple_point()));
    let spec = spec(has_law);
    let cases = labels.as_chunks::<LABEL>().0.iter().map(|label| {
        let input = natural(&water(label));
        let expected = match &law {
            Some(law) if is_below(&input, law) => law.expected.clone(),
            _ => natural(&Phase::ALL[label[2] as usize % PHASES]),
        };
        (input, expected)
    });

    let mut known = LabelSet::default();
    for (input, target) in cases.clone() {
        known.insert(RawSample::new(input, target));
    }
    if known.is_empty() {
        return (Outcome::Empty, None, None);
    }
    let suite = cases.map(|(input, expected)| RawCase { input, expected });
    let task = Task::new(spec, suite, law.clone()).expect("cases agree with the law");

    let builder = Builder {
        trainer: &SimpleMlpTrainer::default(),
        evaluator: &LocalEvalRunner::default(),
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    };
    let (outcome, weights) = match builder.build(&task, &known) {
        Ok(weights) => (Outcome::Frozen, Some(weights)),
        Err(BuildError::NotReady(_)) => (Outcome::NotReady, draft(&spec, &known)),
        Err(_) => (Outcome::NotReady, None),
    };
    (outcome, Some(task), weights)
}

/// What training alone comes up with, to show where it fails.
fn draft(spec: &FunctionSpec, labels: &LabelSet) -> Option<WeightArtifact> {
    let trainer = SimpleMlpTrainer::default();
    let mut rng = Rng::seeded(spec.hash.as_raw());
    let weights = trainer.initialize(spec, &mut rng);
    let mut session = TrainingSession::new(weights, rng);
    let samples: Vec<_> = (labels.samples())
        .map(|sample| sample.encode(spec))
        .collect::<Result<_, _>>()
        .ok()?;
    trainer.fit(&mut session, &samples).ok()?;
    Some(session.weights)
}

/// How likely each phase is.
fn probabilities(weights: &WeightArtifact, water: Water) -> [f32; PHASES] {
    let (mut input, mut output) = ([0.0; 2], [0.0; PHASES]);
    let mut hidden = [0.0; function::HIDDEN];
    encoding::encode(&water, &mut input);
    weights.network().forward(&input, &mut hidden, &mut output);
    output
}

fn phase(weights: &WeightArtifact, water: Water) -> Phase {
    Phase::read(&probabilities(weights, water))
}

/// What water really is there, as its place in [`Phase::ALL`].
#[unsafe(no_mangle)]
pub extern "C" fn measure(temperature: f32, pressure: f32) -> u32 {
    nature::measure(Water {
        temperature,
        pressure,
    }) as u32
}

/// The pressure in millibar below which water is gas.
#[unsafe(no_mangle)]
pub extern "C" fn vapour_pressure(temperature: f32) -> f32 {
    nature::vapour_pressure(temperature)
}

/// Where the page writes its labels.
#[unsafe(no_mangle)]
pub extern "C" fn labels() -> *mut f32 {
    LAB.with_borrow_mut(|lab| lab.labels.as_mut_ptr())
}

/// Trains on the first `count` labels, with or without the law.
#[unsafe(no_mangle)]
pub extern "C" fn train(count: usize, has_law: bool) -> Outcome {
    LAB.with_borrow_mut(|lab| {
        let count = count.min(MAX_LABELS);
        let (outcome, task, weights) = build(&lab.labels[..count * LABEL], has_law);
        lab.bytes = weights
            .as_ref()
            .map(WeightArtifact::to_bytes)
            .unwrap_or_default();
        lab.weights = weights;
        lab.task = task;
        outcome
    })
}

/// Whether the current network keeps the law for every input: 0 if proven, 1 if broken, 2 if
/// neither could be shown.
#[unsafe(no_mangle)]
pub extern "C" fn prove() -> u32 {
    LAB.with_borrow_mut(|lab| {
        let Some(weights) = &lab.weights else {
            return 2;
        };
        let spec = spec(true);
        let law = RawLaw::from(below_the_triple_point());
        let region = Region::of(&spec, &law).expect("the law is about declared numbers");
        let (code, input) = match BoundProver::default().prove(&spec, weights, &law, &region) {
            Verdict::Proven => return 0,
            Verdict::Broken { input } => (1, input),
            Verdict::Undecided { input } => (2, input),
            Verdict::Rejected { .. } => return 2,
        };
        lab.counterexample = [input[0], 10_f32.powf(input[1])];
        code
    })
}

/// Writes the current network and its law down for Lean. Returns the length of the text, which is 0
/// if there is no law or no proof.
#[unsafe(no_mangle)]
pub extern "C" fn write_proof() -> usize {
    LAB.with_borrow_mut(|lab| {
        lab.proof = match (&lab.task, &lab.weights) {
            (Some(task), Some(weights)) if !task.laws().is_empty() => {
                LeanProver::export(task, weights).unwrap_or_default()
            }
            _ => String::new(),
        };
        lab.proof.len()
    })
}

/// The text from [`write_proof`].
#[unsafe(no_mangle)]
pub extern "C" fn proof() -> *const u8 {
    LAB.with_borrow(|lab| lab.proof.as_ptr())
}

/// Temperature and pressure of the input that [`prove`] found.
#[unsafe(no_mangle)]
pub extern "C" fn counterexample() -> *const f32 {
    LAB.with_borrow(|lab| lab.counterexample.as_ptr())
}

/// The answer for one input, as its place in [`Phase::ALL`].
#[unsafe(no_mangle)]
pub extern "C" fn answer(temperature: f32, pressure: f32) -> u32 {
    LAB.with_borrow(|lab| {
        (lab.weights.as_ref()).map_or(0, |weights| {
            let water = Water {
                temperature,
                pressure,
            };
            phase(weights, water) as u32
        })
    })
}

/// How likely each phase is across the map: first the whole map for solid, then for liquid and for
/// gas, each row by row from the lowest pressure to the highest.
#[unsafe(no_mangle)]
pub extern "C" fn map() -> *const f32 {
    LAB.with_borrow_mut(|lab| {
        if let Some(weights) = &lab.weights {
            let last = (SIDE - 1) as f32;
            for index in 0..SIDE * SIDE {
                let (x, y) = ((index % SIDE) as f32 / last, (index / SIDE) as f32 / last);
                let likely = probabilities(weights, Water::at(x, y));
                for (plane, value) in likely.into_iter().enumerate() {
                    lab.map[plane * SIDE * SIDE + index] = value;
                }
            }
        }
        lab.map.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn map_side() -> usize {
    SIDE
}

/// The file that would go into `.nemalite/artifacts/`.
#[unsafe(no_mangle)]
pub extern "C" fn bytes() -> *const u8 {
    LAB.with_borrow(|lab| lab.bytes.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn bytes_len() -> usize {
    LAB.with_borrow(|lab| lab.bytes.len())
}

/// Calls the network `count` times, for timing. The result keeps the compiler from skipping it.
#[unsafe(no_mangle)]
pub extern "C" fn call_repeatedly(count: u32) -> u32 {
    LAB.with_borrow(|lab| {
        let Some(weights) = &lab.weights else {
            return 0;
        };
        (0..count)
            .map(|i| {
                let water = Water {
                    temperature: (i % 97) as f32,
                    pressure: 1.0 + (i % 89) as f32,
                };
                phase(weights, water) as u32
            })
            .sum()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `check.mjs` expects the same from the WebAssembly build.
    #[test]
    fn weights_do_not_depend_on_the_platform() {
        let labels: &[f32] = &include!("../sample.json");
        for (has_law, checksum) in [
            (false, 0x68a1_3a73_b9f2_f741),
            (true, 0xaaa5_b4e4_b37b_4130),
        ] {
            let (outcome, _, weights) = build(labels, has_law);
            assert_eq!(outcome, Outcome::Frozen);
            let bytes = weights.unwrap().to_bytes();
            assert_eq!(
                u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
                checksum
            );
        }
    }

    #[test]
    fn the_sample_is_what_water_does() {
        let labels: &[f32] = &include!("../sample.json");
        for label in labels.as_chunks::<LABEL>().0 {
            assert_eq!(measure(label[0], label[1]) as f32, label[2], "{label:?}");
        }
    }

    #[test]
    fn contradictions_are_refused_but_shown() {
        let (outcome, _, weights) = build(&[50.0, 50.0, 1.0, 50.0, 50.0, 0.0], false);
        assert_eq!(outcome, Outcome::NotReady);
        assert!(weights.is_some());
        assert_eq!(build(&[], false).0, Outcome::Empty);
    }

    #[test]
    fn the_law_overrules_a_label() {
        let (outcome, _, weights) = build(&[20.0, 3.0, 1.0, 20.0, 1013.0, 1.0], true);
        assert_eq!(outcome, Outcome::Frozen);
        let thin = Water {
            temperature: 20.0,
            pressure: 3.0,
        };
        assert_eq!(phase(&weights.unwrap(), thin), Phase::Gas);
    }
}
