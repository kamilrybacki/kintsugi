//! The program on the start page: visitors place labels, and Kintsugi trains and proves a network
//! right in their browser.
//!
//! It is the same trainer and prover that runs in a terminal. The page talks to it through plain
//! numbers and shared memory, so there is no generated JavaScript in between.
//!
//! ```sh
//! rustup target add wasm32-unknown-unknown
//! cargo build --release --target wasm32-unknown-unknown
//! cp target/wasm32-unknown-unknown/release/playground.wasm ../../playground.wasm
//! node check.mjs
//! ```

mod function;

use std::cell::RefCell;

use compiler::adapters::{BoundProver, LeanProver, LocalEvalRunner, SimpleMlpTrainer};
use compiler::domain::{LabelSet, RawSample, Region, Rng, Task, TrainingSession};
use compiler::ports::{LawProver, ModelTrainer, Verdict};
use compiler::services::{BuildConfig, BuildError, Builder};
use kintsugi::domain::{RawCase, RawLaw};
use kintsugi::{FunctionSpec, WeightArtifact, encoding};

pub use function::{Rack, spec, too_hot};

/// One label takes three numbers: load, temperature, and 1 or 0 for the answer.
const LABEL: usize = 3;
const MAX_LABELS: usize = 200;
/// Points per side of the map.
const SIDE: usize = 81;

/// The result of [`train`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Outcome {
    /// All labels are matched and the rule, if there is one, is proven.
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
        map: vec![0.0; SIDE * SIDE],
        task: None,
        weights: None,
        bytes: Vec::new(),
        proof: String::new(),
        counterexample: [0.0; 2],
    });
}

/// Builds a network from labels, exactly as `freeze()` would.
///
/// A label that contradicts the rule is corrected first, because the rule wins.
pub fn build(
    labels: &[f32],
    limit: Option<f32>,
) -> (Outcome, Option<Task>, Option<WeightArtifact>) {
    let rule = limit.map(|limit| RawLaw::from(too_hot(limit)));
    let spec = spec(rule.is_some());
    let cases = labels.as_chunks::<LABEL>().0.iter().map(|label| {
        let overruled = limit.is_some_and(|limit| label[1] >= limit);
        let expected = if overruled { 1.0 } else { label[2] };
        (label[..2].to_vec(), vec![expected])
    });

    let mut known = LabelSet::default();
    for (input, target) in cases.clone() {
        known.insert(RawSample::new(input, target));
    }
    if known.is_empty() {
        return (Outcome::Empty, None, None);
    }
    let suite = cases.map(|(input, expected)| RawCase { input, expected });
    let task = Task::new(spec, suite, rule).expect("cases agree with the rule");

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

fn probability(weights: &WeightArtifact, rack: Rack) -> f32 {
    let (mut input, mut output) = ([0.0; 2], [0.0; 1]);
    let mut hidden = [0.0; function::HIDDEN];
    encoding::encode(&rack, &mut input);
    weights.network().forward(&input, &mut hidden, &mut output);
    output[0]
}

/// Where the page writes its labels.
#[unsafe(no_mangle)]
pub extern "C" fn labels() -> *mut f32 {
    LAB.with_borrow_mut(|lab| lab.labels.as_mut_ptr())
}

/// Trains on the first `count` labels. `limit` is the temperature of the rule, or NaN for none.
#[unsafe(no_mangle)]
pub extern "C" fn train(count: usize, limit: f32) -> Outcome {
    LAB.with_borrow_mut(|lab| {
        let count = count.min(MAX_LABELS);
        let limit = (!limit.is_nan()).then_some(limit);
        let (outcome, task, weights) = build(&lab.labels[..count * LABEL], limit);
        lab.bytes = weights
            .as_ref()
            .map(WeightArtifact::to_bytes)
            .unwrap_or_default();
        lab.weights = weights;
        lab.task = task;
        outcome
    })
}

/// Whether the current network keeps the rule for every input: 0 if proven, 1 if broken, 2 if
/// neither could be shown.
#[unsafe(no_mangle)]
pub extern "C" fn prove(limit: f32) -> u32 {
    LAB.with_borrow_mut(|lab| {
        let Some(weights) = &lab.weights else {
            return 2;
        };
        let spec = spec(true);
        let law = RawLaw::from(too_hot(limit));
        let region = Region::of(&spec, &law).expect("the rule is about a declared number");
        let (code, input) = match BoundProver::default().prove(&spec, weights, &law, &region) {
            Verdict::Proven => return 0,
            Verdict::Broken { input } => (1, input),
            Verdict::Undecided { input } => (2, input),
            Verdict::Rejected { .. } => return 2,
        };
        lab.counterexample.copy_from_slice(&input);
        code
    })
}

/// Writes the current network and its rule down for Lean. Returns the length of the text, which is 0
/// if there is no rule or no proof.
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

/// Load and temperature of the input that [`prove`] found.
#[unsafe(no_mangle)]
pub extern "C" fn counterexample() -> *const f32 {
    LAB.with_borrow(|lab| lab.counterexample.as_ptr())
}

/// The probability of "on" for one input.
#[unsafe(no_mangle)]
pub extern "C" fn answer(load: f32, temperature: f32) -> f32 {
    LAB.with_borrow(|lab| {
        (lab.weights.as_ref()).map_or(0.0, |weights| {
            probability(weights, Rack { load, temperature })
        })
    })
}

/// The probability of "on" across the map, row by row from the coolest to the hottest.
#[unsafe(no_mangle)]
pub extern "C" fn map() -> *const f32 {
    LAB.with_borrow_mut(|lab| {
        if let Some(weights) = &lab.weights {
            let last = (SIDE - 1) as f32;
            for (index, slot) in lab.map.iter_mut().enumerate() {
                let (x, y) = ((index % SIDE) as f32 / last, (index / SIDE) as f32 / last);
                *slot = probability(weights, Rack::at(x, y));
            }
        }
        lab.map.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn map_side() -> usize {
    SIDE
}

/// The file that would go into `.seams/artifacts/`.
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
pub extern "C" fn call_repeatedly(count: u32) -> f32 {
    LAB.with_borrow(|lab| {
        let Some(weights) = &lab.weights else {
            return 0.0;
        };
        (0..count)
            .map(|i| {
                probability(
                    weights,
                    Rack::at((i % 97) as f32 / 96.0, (i % 89) as f32 / 88.0),
                )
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
        for (limit, checksum) in [
            (None, 0xf2ae_c478_8a9c_02bd),
            (Some(85.0), 0x0052_f5c9_a872_1491),
        ] {
            let (outcome, _, weights) = build(labels, limit);
            assert_eq!(outcome, Outcome::Frozen);
            let bytes = weights.unwrap().to_bytes();
            assert_eq!(
                u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
                checksum
            );
        }
    }

    #[test]
    fn contradictions_are_refused_but_shown() {
        let (outcome, _, weights) = build(&[50.0, 50.0, 1.0, 50.0, 50.0, 0.0], None);
        assert_eq!(outcome, Outcome::NotReady);
        assert!(weights.is_some());
        assert_eq!(build(&[], None).0, Outcome::Empty);
    }
}
