//! Compiles a function declared with `#[neural_fn]` ahead of time, without any live traffic.
#![cfg(feature = "online-tuning")]

use compiler::adapters::{FsArtifactStore, LocalEvalRunner, MockTeacher, SimpleMlpTrainer};
use compiler::domain::EvalSuite;
use compiler::ports::ArtifactStore;
use compiler::services::{CompilationConfig, CompilationService};
use kintsugi::{EvalCase, neural_fn};

fn corners() -> Vec<EvalCase<[f32; 2], bool>> {
    [-0.8, 0.8]
        .into_iter()
        .flat_map(|x| [-0.8, 0.8].map(|y| EvalCase::new([x, y], x * y < 0.0)))
        .collect()
}

#[neural_fn(
    behavior = "True if the two numbers have different signs.",
    acceptance = "pass rate >= 100%",
    eval_suite = [corners]
)]
fn signs_differ(numbers: [f32; 2]) -> bool;

#[test]
fn a_declared_function_can_be_compiled_ahead_of_time() {
    let declared = signs_differ::unfreeze();
    let spec = declared.spec();
    let suite = EvalSuite::new(spec, declared.eval_suite()).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let service = CompilationService {
        teacher: MockTeacher::new(1).with_rule("signs_differ", |row| {
            let [x, y] = row.values() else { unreachable!() };
            x * y < 0.0
        }),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        store: FsArtifactStore::rooted_at(dir.path()),
        config: CompilationConfig::default(),
    };
    let outcome = pollster::block_on(service.compile(spec, &suite)).unwrap();
    assert_eq!(outcome.report.pass_rate(), 1.0);
    assert_eq!(service.store.load(spec).unwrap(), Some(outcome.weights));
}
