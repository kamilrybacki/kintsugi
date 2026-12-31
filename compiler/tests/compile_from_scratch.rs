//! Compiles real networks with the real adapters; only the teacher is a mock.

use compiler::adapters::{
    BoundProver, FsArtifactStore, LocalEvalRunner, MockTeacher, SimpleMlpTrainer,
};
use compiler::domain::{LabelSet, RawSample, Rng, Source, Task};
use compiler::ports::{ArtifactStore, EvalRunner};
use compiler::services::{
    BuildConfig, Builder, CompilationConfig, CompilationService, CompileError,
};
use nemalite::domain::{
    Activation, Asked, Feature, FeatureRow, FunctionSpec, Hidden, RawCase, SpecHash,
};
use nemalite::goal::{false_alarms, mean, misses};
use nemalite::law::{Law, at_least};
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
        misses().at_most(0.01).named("few_misses"),
        (mean(far_out) * 3.0 + false_alarms())
            .minimize()
            .named("little_trouble"),
    ];
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    for (hidden, checksum) in [
        (XOR.hidden, "c5939096efc1754f"),
        (Hidden::Grown, "3208c2509b195b90"),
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

/// And for networks that learn from masters: trees, other networks, and what they say about invented inputs.
#[test]
fn weights_from_facts_are_identical_on_every_platform() {
    const INPUTS: &[Feature] = &[
        Feature::range("x", -1.0, 1.0),
        Feature::range("y", -1.0, 1.0),
    ];
    let mut rng = Rng::seeded(3);
    let mut labels = LabelSet::default();
    for _ in 0..300 {
        // Coarse numbers, so that some inputs come up more than once.
        let (x, y) = (
            rng.below(21) as f32 / 10.0 - 1.0,
            rng.below(21) as f32 / 10.0 - 1.0,
        );
        let happened = xor(x, y) != (rng.unit() < 0.15);
        labels.observe(RawSample::new([x, y], [f32::from(happened)]).by(Source::Metric));
    }
    assert!(labels.inputs().count() < labels.len());
    let builder = Builder {
        trainer: &SimpleMlpTrainer::default(),
        evaluator: &LocalEvalRunner::default(),
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    };
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    for (hidden, goals, shape, checksum) in [
        (Hidden::Neurons(8), vec![], "2 → 8 → 1", "92feac27986182d7"),
        (
            Hidden::Grown,
            vec![],
            "2 → 14 pieces → 33 → 33 → 1",
            "fc01173fc3f21f63",
        ),
        (
            Hidden::Grown,
            vec![misses().at_most(0.4).named("few_misses")],
            "2 → 14 pieces → 33 → 33 → 1",
            "fc01173fc3f21f63",
        ),
    ] {
        let case = |x: f32, y: f32| RawCase {
            input: vec![x, y],
            expected: vec![f32::from(xor(x, y))],
        };
        let spec = FunctionSpec {
            inputs: INPUTS,
            hidden,
            ..XOR
        };
        let law = Law::when(at_least("x", 0.5))
            .and(at_least("y", 0.5))
            .returns(false);
        let laws = (hidden == Hidden::Grown).then(|| law.into());
        let task = Task::new(spec, [case(0.5, -0.5), case(-0.5, -0.5)], laws).unwrap();
        let weights = builder
            .build(&task.with_goals(goals).unwrap(), &labels)
            .unwrap();
        let found = (weights.shape.to_string(), hex(&weights.to_bytes()[40..48]));
        assert_eq!(found, (shape.to_owned(), checksum.to_owned()));
    }
}

/// The same where trees, straight lines and networks all have a say, and where trees have cut. Some machines
/// are worse than others for no reason, old ones are, and those that stand in the cold.
#[test]
fn weights_from_all_masters_are_identical_on_every_platform() {
    const INPUTS: &[Feature] = &[
        Feature::range("machine", 0.0, 49.0),
        Feature::range("warmth", 0.0, 1.0),
        Feature::range("age", 0.0, 1.0),
    ];
    let mut rng = Rng::seeded(4);
    let mut labels = LabelSet::default();
    for _ in 0..900 {
        let machine = rng.below(50);
        // Most of them are small.
        let warmth = rng.unit() * rng.unit() * rng.unit();
        let age = rng.unit();
        let is_bad = if machine * 7 % 11 < 4 { 0.25 } else { 0.0 };
        let chance = 0.1 + is_bad + 0.5 * age - if warmth > 0.05 { 0.3 } else { 0.0 };
        let broke = f32::from(rng.unit() < chance);
        let row = RawSample::new([machine as f32, warmth, age], [broke]);
        labels.observe(row.by(Source::Metric));
    }
    let builder = Builder {
        trainer: &SimpleMlpTrainer::default(),
        evaluator: &LocalEvalRunner { tolerance: 1.0 },
        prover: &BoundProver::default(),
        config: BuildConfig::default(),
    };
    let spec = FunctionSpec {
        inputs: INPUTS,
        hidden: Hidden::Grown,
        ..XOR
    };
    let case = RawCase {
        input: vec![1.0, 0.5, 0.5],
        expected: vec![0.0],
    };
    let task = Task::new(spec, [case], []).unwrap();
    let weights = builder.build(&task, &labels).unwrap();
    let bytes = weights.to_bytes();
    let checksum: String = bytes[40..48].iter().map(|b| format!("{b:02x}")).collect();
    let found = (weights.shape.to_string(), checksum);
    let expected = ("3 → 274 pieces → 64 → 32 → 1", "0530f71953b7baac");
    assert_eq!(found, (expected.0.to_owned(), expected.1.to_owned()));
}

#[test]
fn compiling_again_needs_no_teacher() {
    let dir = tempfile::tempdir().unwrap();
    let task = xor_task(XOR);
    let first = block_on(service(1, dir.path()).compile(&task)).unwrap();
    std::fs::remove_dir_all(dir.path().join(".nemalite/artifacts")).unwrap();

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
