//! Compiles real networks with the real adapters; only the teacher is a mock.

use compiler::adapters::{
    BoundProver, FsArtifactStore, LocalEvalRunner, MockTeacher, SimpleMlpTrainer,
};
use compiler::domain::Task;
use compiler::ports::{ArtifactStore, EvalRunner};
use compiler::services::{CompilationConfig, CompilationService, CompileError};
use nemalite::domain::{
    Activation, Asked, Feature, FeatureRow, FunctionSpec, Hidden, RawCase, SpecHash,
};
use nemalite::goal::{false_alarms, mean, misses};
use pollster::block_on;

/// The sign of `x * y`: XOR on a plane, which no linear model can represent.
const XOR: FunctionSpec = FunctionSpec {
    hash: SpecHash::of(&["xor"]),
    name: "xor",
    module: "compile_from_scratch",
    behavior: "True when exactly one of the two numbers is positive.",
    inputs: &[Feature::real("x"), Feature::real("y")],
    outputs: &[Feature::flag("result")],
    activation: Activation::Sigmoid,
    asked: Asked::Values,
    hidden: Hidden::Neurons(8),
    sealed: false,
    crate_root: "",
};

fn xor(x: f32, y: f32) -> bool {
    (x > 0.0) != (y > 0.0)
}

/// A grid over all four quadrants, leaving out the ambiguous zone around the axes.
fn xor_task(spec: FunctionSpec) -> Task {
    let ticks = [-0.9, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 0.9];
    let cases = ticks.iter().flat_map(|&x| {
        ticks.iter().map(move |&y| RawCase {
            input: vec![x, y],
            expected: vec![f32::from(xor(x, y))],
        })
    });
    Task::new(spec, cases, []).unwrap()
}

type Service = CompilationService<
    MockTeacher,
    SimpleMlpTrainer,
    LocalEvalRunner,
    BoundProver,
    FsArtifactStore,
>;

fn service(seed: u64, root: &std::path::Path) -> Service {
    CompilationService {
        teacher: MockTeacher::new(seed)
            .with_rule("xor", |row| xor(row.number("x"), row.number("y"))),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::rooted_at(root),
        config: CompilationConfig::default(),
    }
}

#[test]
fn learns_xor_from_scratch() {
    let task = xor_task(XOR);
    // Several seeds, so that this does not merely document one lucky initialization.
    for seed in 0..5 {
        let dir = tempfile::tempdir().unwrap();
        let service = service(seed, dir.path());
        let outcome =
            block_on(service.compile(&task)).unwrap_or_else(|error| panic!("seed {seed}: {error}"));

        // What was stored is what was evaluated, and it survives the trip through the file.
        let stored = service.store.load(&XOR).unwrap().unwrap();
        assert_eq!(stored, outcome.weights);
        let report = service.evaluator.evaluate(&XOR, &stored, &task.suite);
        assert_eq!(report.failures, []);
    }
}

/// The promise behind recorded labels: same labels, same bytes, on every machine. This runs on
/// Linux, macOS and Windows in CI, with different processors and math libraries.
#[test]
fn weights_are_identical_on_every_platform() {
    let dir = tempfile::tempdir().unwrap();
    let outcome = block_on(service(1, dir.path()).compile(&xor_task(XOR))).unwrap();
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    // Bytes 40 to 48 of a weight file are the checksum of everything else.
    assert_eq!(hex(&outcome.weights.to_bytes()[40..48]), "4f4edffde6e72c57");
}

/// The same promise for a network that looks for its own shape: the whole search is reproducible.
#[test]
fn grown_weights_are_identical_on_every_platform() {
    let grown = FunctionSpec {
        hidden: Hidden::Grown,
        ..XOR
    };
    let dir = tempfile::tempdir().unwrap();
    let outcome = block_on(service(1, dir.path()).compile(&xor_task(grown))).unwrap();
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let bytes = outcome.weights.to_bytes();
    assert_eq!(outcome.weights.shape.to_string(), "2 → 4 → 3 → 3 → 1");
    assert_eq!(hex(&bytes[40..48]), "06afcd3455e04d7a");
}

/// And for one with goals, although it takes a search to find out what they ask for.
#[test]
fn weights_with_goals_are_identical_on_every_platform() {
    let far_out = |point: FeatureRow<'_>, right: bool, answer: bool| {
        f32::from(right != answer) * (point.number("x") * point.number("x") + 0.1)
    };
    let goals = [
        misses().at_most(0.002).named("few_misses"),
        (mean(far_out) * 3.0 + false_alarms())
            .minimize()
            .named("little_trouble"),
    ];
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    for (hidden, checksum) in [
        (XOR.hidden, "2aebf867dc88ce8f"),
        (Hidden::Grown, "0de11f1110298453"),
    ] {
        let task = xor_task(FunctionSpec { hidden, ..XOR });
        let task = task.with_goals(goals.clone()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let outcome = block_on(service(1, dir.path()).compile(&task)).unwrap();
        let lockfile = std::fs::read_to_string(dir.path().join("nemalite.lock")).unwrap();
        assert!(lockfile.contains("few_misses: "), "{lockfile}");
        assert_eq!(hex(&outcome.weights.to_bytes()[40..48]), checksum);
    }
}

#[test]
fn compiling_again_needs_no_teacher() {
    let dir = tempfile::tempdir().unwrap();
    let task = xor_task(XOR);
    let first = block_on(service(1, dir.path()).compile(&task)).unwrap();
    std::fs::remove_dir_all(dir.path().join(".seams/artifacts")).unwrap();

    let mut without_teacher = service(1, dir.path());
    without_teacher.teacher = MockTeacher::new(0);
    let again = block_on(without_teacher.compile(&task)).unwrap();
    assert_eq!(again.weights.to_bytes(), first.weights.to_bytes());
}

#[test]
fn a_network_that_cannot_represent_the_task_is_rejected() {
    let too_small = FunctionSpec {
        hidden: Hidden::Neurons(1),
        ..XOR
    };
    let dir = tempfile::tempdir().unwrap();
    let mut service = service(1, dir.path());
    service.config.max_rounds = 2;
    let error = block_on(service.compile(&xor_task(too_small))).unwrap_err();
    assert!(matches!(error, CompileError::NotReady { rounds: 2, .. }));
    assert_eq!(service.store.load(&too_small).unwrap(), None);
}
