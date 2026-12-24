use compiler::adapters::*;
use compiler::domain::Task;
use compiler::services::{CompilationConfig, CompilationService};
use triage::is_urgent;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let declared = is_urgent::unfreeze().task();
    let task = Task::new(declared.spec, declared.eval_suite, declared.laws)?;

    let service = CompilationService {
        teacher: OpenAiTeacher::new(OpenAiConfig::from_env()?),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::new(),
        config: CompilationConfig {
            initial_samples: 500,
            ..CompilationConfig::default()
        },
    };
    let outcome = pollster::block_on(service.compile(&task))?;

    println!("ready with {} labels", outcome.labels);
    Ok(())
}
