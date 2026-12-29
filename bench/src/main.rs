//! Lets Nemalite decide about a stream of the benchmark, one row at a time, and prints its answers.
//!
//! ```sh
//! cargo run --release -p bench -- <stream.csv>
//! ```
//!
//! It does what `compiler::learn_in` does: decide, hear what was right, go on. Without a law and without an
//! eval case, because nobody else gets one.

use std::error::Error;

use compiler::adapters::{
    BoundProver, FsArtifactStore, LocalEvalRunner, NoTeacher, SimpleMlpTrainer,
};
use compiler::domain::{EvalReport, EvalSuite};
use compiler::ports::EvalRunner;
use compiler::services::{OnlineTuningConfig, OnlineTuningService};
use nemalite::domain::{Activation, Asked, Feature, FunctionSpec, Hidden, RawCase, SpecHash};
use nemalite::feedback::{Report, Verdict};
use nemalite::tuning::{TuningBackend, TuningTask};
use nemalite::{WeightArtifact, inference};

/// A task needs an eval case. This one has two, and that's how they are told from the single ones that answers
/// are compared with. They always pass.
#[derive(Debug)]
struct WithoutCases;

impl EvalRunner for WithoutCases {
    fn evaluate(
        &self,
        spec: &FunctionSpec,
        weights: &WeightArtifact,
        suite: &EvalSuite,
    ) -> EvalReport {
        if suite.cases().len() == 2 {
            return EvalReport {
                cases: 2,
                loss: 0.0,
                failures: Vec::new(),
            };
        }
        LocalEvalRunner::default().evaluate(spec, weights, suite)
    }
}

fn feature(column: &str) -> Feature {
    let mut parts = column.split(':');
    let name: &'static str = parts.next().expect("a name").to_owned().leak();
    let number = |part: Option<&str>| part.and_then(|part| part.parse().ok());
    match (number(parts.next()), number(parts.next())) {
        (Some(min), Some(max)) => Feature::range(name, min, max),
        _ => Feature::flag(name),
    }
}

/// The position of the likeliest class. A single flag stands for two of them.
fn class(answer: &[f32]) -> usize {
    match answer {
        [yes] => usize::from(*yes > 0.5),
        all => (1..all.len()).fold(0, |best, i| if all[i] > all[best] { i } else { best }),
    }
}

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let path = std::env::args().nth(1).ok_or("which stream?")?;
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines();
    let mut columns: Vec<_> = lines.next().ok_or("an empty file")?.split(',').collect();
    columns.pop();
    let inputs: Vec<_> = columns.into_iter().map(feature).collect();
    let rows = lines.map(|line| line.split(',').map(str::parse).collect());
    let rows = rows.collect::<Result<Vec<Vec<f32>>, _>>()?;
    let classes = rows.iter().map(|row| row[inputs.len()] as usize).max();
    let outputs = match classes.unwrap_or(1) {
        1 => vec![Feature::flag("yes")],
        most => vec![Feature::flag("option"); most + 1],
    };
    let one_hot = |class: usize| -> Vec<f32> {
        match outputs.len() {
            1 => vec![class as f32],
            count => (0..count).map(|i| f32::from(i == class)).collect(),
        }
    };

    let folder = std::env::temp_dir().join(format!("nemalite-bench-{}", std::process::id()));
    let case = |value: f32| RawCase {
        input: (inputs.iter())
            .map(|feature| feature.denormalize(value))
            .collect(),
        expected: one_hot(0),
    };
    let is_auto = std::env::var("HIDDEN").is_ok_and(|hidden| hidden == "auto");
    let task = TuningTask {
        spec: FunctionSpec {
            hash: SpecHash::from_raw(1),
            name: "decide",
            module: "bench",
            behavior: "",
            inputs: inputs.clone().leak(),
            outputs: outputs.clone().leak(),
            activation: Activation::Sigmoid,
            asked: match outputs.len() {
                1 => Asked::YesOrNo,
                _ => Asked::Largest,
            },
            hidden: if is_auto {
                Hidden::Grown
            } else {
                Hidden::Neurons(16)
            },
            sealed: false,
            crate_root: "",
        },
        eval_suite: vec![case(0.0), case(1.0)],
        laws: Vec::new(),
        goals: Vec::new(),
    };
    let has_events = std::env::var("EVENTS").is_ok();
    let service = OnlineTuningService::new(
        NoTeacher,
        SimpleMlpTrainer::default(),
        WithoutCases,
        BoundProver::default(),
        FsArtifactStore::rooted_at(&folder),
        OnlineTuningConfig {
            // Nobody restarts the benchmark.
            remember_decisions: false,
            record_progress: has_events,
            ..OnlineTuningConfig::self_learning()
        },
    );
    let (mut checkpoint, mut learner) = service.start(task)?;
    let mut in_use = checkpoint.frozen.take();
    for row in &rows {
        let (input, right) = row.split_at(inputs.len());
        let weights = in_use.as_ref().unwrap_or(&checkpoint.weights);
        let seen: Vec<_> = (inputs.iter().zip(input))
            .map(|(feature, &value)| feature.normalize(value))
            .collect();
        let mut hidden = vec![0.0; weights.shape.hidden];
        let mut answer = vec![0.0; outputs.len()];
        (weights.network()).forward(&seen, &mut hidden, &mut answer);
        let said = class(&answer);
        println!("{said}");
        let report = Report {
            input: input.to_vec(),
            answer: one_hot(said),
            chance: 1.0,
            verdict: Verdict::Right(one_hot(right[0] as usize)),
        };
        checkpoint = learner.hear(&[report])?;
        if let Some(weights) = checkpoint.frozen.take() {
            in_use = Some(weights);
        }
    }
    if has_events {
        for file in std::fs::read_dir(folder.join(".seams/live"))? {
            eprintln!("{}", std::fs::read_to_string(file?.path())?);
        }
    }
    if let Some(weights) = in_use {
        let bytes = inference::HEADER_LEN + 4 * weights.params.len();
        eprintln!("bytes {bytes}");
    }
    let _ = std::fs::remove_dir_all(folder);
    Ok(())
}
