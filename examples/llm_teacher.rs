//! Compiles a nematic function ahead of time, with a language model as teacher.
//!
//! Works with every server that offers `/v1/chat/completions`:
//!
//! ```sh
//! export OPENAI_BASE_URL=http://localhost:11434/v1   # Ollama; leave out for OpenAI itself
//! export OPENAI_API_KEY=...                          # if the server wants one
//! export OPENAI_MODEL=qwen3:8b
//! cargo run --release --example llm_teacher --features openai
//! ```

#[allow(dead_code)] // Only the ticket and its eval suites are of interest here.
mod support;

use std::error::Error;
use std::process::ExitCode;

use compiler::adapters::{
    BoundProver, FsArtifactStore, LocalEvalRunner, OpenAiConfig, OpenAiTeacher, SimpleMlpTrainer,
};
use compiler::domain::{FeatureRow, Task};
use compiler::services::{CompilationConfig, CompilationService, CompileError};
use nemalite::nematic_fn;
use pollster::block_on;
use support::{TicketFeatures, never_for_billing, test_billing, test_outages};

// More explicit than `support::is_urgent`: the description is all the model has to go by, so
// whatever the eval suite expects has to follow from it.
#[nematic_fn(
    behavior = "Determines whether a support ticket is an urgent infrastructure outage. \
                Billing tickets are never urgent. Any other ticket is urgent if more than 40% of \
                requests fail (error_rate is in percent), or if it mentions an outage and affects \
                more than 2500 users.",
    eval_suite = [test_outages, test_billing],
    always = [never_for_billing]
)]
fn needs_on_call(ticket: TicketFeatures) -> bool;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let config = OpenAiConfig::from_env()?;
    println!("Asking {} at {} ...", config.model, config.base_url);
    let service = CompilationService {
        teacher: OpenAiTeacher::new(config),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::new(),
        config: CompilationConfig {
            initial_samples: 500,
            refinement_samples: 100,
            ..CompilationConfig::default()
        },
    };

    let declared = needs_on_call::unfreeze().task();
    let task = Task::new(declared.spec, declared.eval_suite, declared.laws)?;
    let result = block_on(service.compile(&task));
    println!("{:?}", service.teacher.usage());

    match result {
        Ok(outcome) => {
            println!(
                "Ready after {} round(s) with {} labels. Everything is in .nemalite/.",
                outcome.rounds, outcome.labels
            );
            Ok(())
        }
        Err(error) => {
            if let CompileError::NotReady { shortcomings, .. } = &error {
                println!("Eval cases on which teacher and eval suite seem to disagree:");
                for failure in &shortcomings.report.failures {
                    let row = FeatureRow::new(task.spec.inputs, &failure.input);
                    println!(
                        "  expected {}, got {:.2} for {row}",
                        failure.expected[0], failure.actual[0]
                    );
                }
            }
            Err(error.into())
        }
    }
}
