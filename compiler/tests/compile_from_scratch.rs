//! Compiles real networks with the real adapters; only the teacher is a mock.

use std::time::Duration;

use compiler::adapters::{FsArtifactStore, LocalEvalRunner, MockTeacher, SimpleMlpTrainer};
use compiler::domain::EvalSuite;
use compiler::ports::{ArtifactStore, EvalRunner};
use compiler::services::{CompilationConfig, CompilationService, CompileError};
use kintsugi::domain::{Acceptance, Activation, Feature, FunctionSpec, RawCase, SpecHash};
use pollster::block_on;

/// The sign of `x * y`: XOR on a plane, which no linear model can represent.
const XOR: FunctionSpec = FunctionSpec {
    hash: SpecHash::of(&["xor"]),
    name: "xor",
    module: "compile_from_scratch",
    behavior: "True when exactly one of the two numbers is positive.",
    acceptance: Acceptance::new(1.0, Some(Duration::from_millis(1))),
    inputs: &[Feature::real("x"), Feature::real("y")],
    outputs: &[Feature::flag("result")],
    activation: Activation::Sigmoid,
    hidden: 8,
    crate_root: "",
};

fn xor(x: f32, y: f32) -> bool {
    (x > 0.0) != (y > 0.0)
}

/// A grid over all four quadrants, leaving out the ambiguous zone around the axes.
fn xor_suite() -> EvalSuite {
    let ticks = [-0.9, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 0.9];
    let cases = ticks.iter().flat_map(|&x| {
        ticks.iter().map(move |&y| RawCase {
            input: vec![x, y],
            expected: vec![f32::from(xor(x, y))],
        })
    });
    EvalSuite::new(&XOR, cases).unwrap()
}

fn service(
    seed: u64,
    root: &std::path::Path,
) -> CompilationService<MockTeacher, SimpleMlpTrainer, LocalEvalRunner, FsArtifactStore> {
    CompilationService {
        teacher: MockTeacher::new(seed)
            .with_rule("xor", |row| xor(row.number("x"), row.number("y"))),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        store: FsArtifactStore::rooted_at(root),
        config: CompilationConfig {
            seed,
            ..CompilationConfig::default()
        },
    }
}

#[test]
fn learns_xor_from_scratch() {
    let suite = xor_suite();
    // Several seeds, so that this does not merely document one lucky initialization.
    for seed in 0..5 {
        let dir = tempfile::tempdir().unwrap();
        let service = service(seed, dir.path());
        let outcome = block_on(service.compile(&XOR, &suite))
            .unwrap_or_else(|error| panic!("seed {seed}: {error}"));
        assert_eq!(outcome.report.pass_rate(), 1.0);

        // What was stored is what was evaluated, and it survives the trip through the file.
        let stored = service.store.load(&XOR).unwrap().unwrap();
        assert_eq!(stored, outcome.weights);
        let report = service.evaluator.evaluate(&XOR, &stored, &suite);
        assert_eq!(report.failures, []);
    }
}

#[test]
fn compilation_is_reproducible() {
    let compile = || {
        let dir = tempfile::tempdir().unwrap();
        block_on(service(1, dir.path()).compile(&XOR, &xor_suite())).unwrap()
    };
    assert_eq!(compile().weights, compile().weights);
}

#[test]
fn a_network_that_cannot_represent_the_task_is_rejected() {
    let too_small = FunctionSpec { hidden: 1, ..XOR };
    let dir = tempfile::tempdir().unwrap();
    let service = service(1, dir.path());
    let error = block_on(service.compile(&too_small, &xor_suite())).unwrap_err();
    assert!(matches!(error, CompileError::NotAccepted { rounds: 5, .. }));
    assert_eq!(service.store.load(&too_small).unwrap(), None);
}
