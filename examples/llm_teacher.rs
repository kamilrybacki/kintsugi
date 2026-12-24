//! Compiles a neural function ahead of time, with a language model as teacher.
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
    FsArtifactStore, LocalEvalRunner, OpenAiConfig, OpenAiTeacher, SimpleMlpTrainer,
};
use compiler::domain::{EvalSuite, FeatureRow};
use compiler::services::{CompilationConfig, CompilationService, CompileError};
use kintsugi::neural_fn;
use pollster::block_on;
use support::{TicketFeatures, test_billing, test_outages};

// More explicit than `support::is_urgent`: the description is all the model has to go by, so
// whatever the eval suite expects has to follow from it.
#[neural_fn(
    behavior = "Determines whether a support ticket is an urgent infrastructure outage. \
                Billing tickets are never urgent. Any other ticket is urgent if more than 40% of \
                requests fail (error_rate is in percent), or if it mentions an outage and affects \
                more than 2500 users.",
    acceptance = "Pass rate >= 0.98, latency < 100us",
    eval_suite = [test_outages, test_billing]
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
        store: FsArtifactStore::new(),
        config: CompilationConfig {
            initial_samples: 500,
            refinement_samples: 100,
            ..CompilationConfig::default()
        },
    };

    let declared = needs_on_call::unfreeze();
    let suite = EvalSuite::new(declared.spec(), declared.eval_suite())?;
    let result = block_on(service.compile(declared.spec(), &suite));
    println!("{:?}", service.teacher.usage());

    match result {
        Ok(outcome) => {
            println!(
                "Accepted after {} round(s) with a pass rate of {}. Stored in .seams/.",
                outcome.rounds,
                outcome.report.pass_rate()
            );
            Ok(())
        }
        Err(error) => {
            if let CompileError::NotAccepted { report, .. } = &error {
                println!("Eval cases on which teacher and eval suite seem to disagree:");
                for failure in &report.failures {
                    let row = FeatureRow::new(declared.spec().inputs, &failure.input);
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
