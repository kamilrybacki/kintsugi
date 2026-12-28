//! Compiles a function declared with `#[nematic_fn]` ahead of time, without any live traffic.
#![cfg(feature = "online-tuning")]

use compiler::adapters::{
    BoundProver, FsArtifactStore, LocalEvalRunner, MockTeacher, SimpleMlpTrainer,
};
use compiler::domain::Task;
use compiler::ports::ArtifactStore;
use compiler::services::{CompilationConfig, CompilationService};
use nemalite::law::{Law, at_least, is, is_not};
use nemalite::tuning::TuningTask;
use nemalite::{EvalCase, Feature, FeatureEncode, WeightArtifact, nematic_fn};

struct Signal {
    load: f32,
    maintenance: bool,
}

impl FeatureEncode for Signal {
    const FEATURES: &'static [Feature] = &[
        Feature::range("load", 0.0, 100.0),
        Feature::flag("maintenance"),
    ];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&[self.load, f32::from(self.maintenance)]);
    }
}

fn obvious() -> Vec<EvalCase<Signal, bool>> {
    [
        (95.0, false, true),
        (10.0, false, false),
        (95.0, true, false),
    ]
    .map(|(load, maintenance, expected)| EvalCase::new(Signal { load, maintenance }, expected))
    .into()
}

fn never_during_maintenance() -> Law<bool> {
    Law::when(is("maintenance")).returns(false)
}

fn always_when_full() -> Law<bool> {
    Law::when(at_least("load", 90.0))
        .and(is_not("maintenance"))
        .returns(true)
}

#[nematic_fn(
    behavior = "True if the load is above 80 and there is no maintenance going on.",
    eval_suite = [obvious],
    always = [never_during_maintenance, always_when_full]
)]
fn needs_attention(signal: Signal) -> bool;

#[nematic_fn(
    behavior = "True if the load is above 80 and there is no maintenance going on.",
    eval_suite = [obvious],
    always = [never_during_maintenance, always_when_full],
    hidden = auto
)]
fn needs_help(signal: Signal) -> bool;

#[test]
fn a_function_can_be_compiled_without_a_size() {
    let weights = compile(needs_help::unfreeze().task());
    assert!(weights.shape.hidden < 16, "{}", weights.shape);
}

#[test]
fn a_declared_function_can_be_compiled_ahead_of_time() {
    compile(needs_attention::unfreeze().task());
}

fn compile(declared: TuningTask) -> WeightArtifact {
    assert_eq!(declared.laws.len(), 2);
    let spec = declared.spec;
    let task = Task::new(spec, declared.eval_suite, declared.laws).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let service = CompilationService {
        teacher: MockTeacher::new(1).with_rule(spec.name, |row| {
            row.number("load") > 80.0 && !row.flag("maintenance")
        }),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::rooted_at(dir.path()),
        config: CompilationConfig::default(),
    };
    let outcome = pollster::block_on(service.compile(&task)).unwrap();
    let stored = service.store.load(&spec).unwrap();
    assert_eq!(stored, Some(outcome.weights.clone()));
    let labels = service.store.load_labels(&spec).unwrap();
    assert_eq!(labels.len(), outcome.labels);
    outcome.weights
}
