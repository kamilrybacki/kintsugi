//! Lets Nemalite decide about a stream of the benchmark, one row at a time, and prints its answers.
//!
//! ```sh
//! cargo run --release -p bench -- <stream.csv>
//! ```
//!
//! It does what `compiler::learn_in` does: decide, hear what was right, go on. Without a law and without an
//! eval case, because nobody else gets one.

use bench::{Failure, Table, WithoutCases, class, hidden, one_hot};
use compiler::adapters::{BoundProver, FsArtifactStore, NoTeacher, SimpleMlpTrainer};
use compiler::services::{OnlineTuningConfig, OnlineTuningService};
use nemalite::feedback::{Report, Verdict};
use nemalite::inference;
use nemalite::tuning::{TuningBackend, TuningTask};

fn main() -> Result<(), Failure> {
    let table = Table::read(&std::env::args().nth(1).ok_or("which stream?")?)?;
    let spec = table.spec(hidden()?);
    let (inputs, outputs) = (spec.inputs, spec.outputs.len());
    let folder = std::env::temp_dir().join(format!("nemalite-bench-{}", std::process::id()));
    // An earlier run with the same number may have been stopped before it could clean up.
    let _ = std::fs::remove_dir_all(&folder);
    let task = TuningTask {
        spec,
        eval_suite: table.cases(),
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
    for row in &table.rows {
        let (input, right) = row.split_at(inputs.len());
        let weights = in_use.as_ref().unwrap_or(&checkpoint.weights);
        let seen: Vec<_> = (inputs.iter().zip(input))
            .map(|(feature, &value)| feature.normalize(value))
            .collect();
        let mut hidden = vec![0.0; weights.shape.hidden];
        let mut answer = vec![0.0; outputs];
        (weights.network()).forward(&seen, &mut hidden, &mut answer);
        let said = class(&answer);
        println!("{said}");
        let report = Report {
            input: input.to_vec(),
            answer: one_hot(said, outputs),
            chance: 1.0,
            verdict: Verdict::Right(one_hot(right[0] as usize, outputs)),
        };
        checkpoint = learner.hear(&[report])?;
        if let Some(weights) = checkpoint.frozen.take() {
            in_use = Some(weights);
        }
    }
    if has_events {
        for file in std::fs::read_dir(folder.join(".nemalite/live"))? {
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
