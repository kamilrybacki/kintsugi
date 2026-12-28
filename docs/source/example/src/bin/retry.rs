use compiler::{adapters::*, domain::Task, services::*};
// docs:retry
use nemalite::{
    EvalCase, Feature, FeatureDecode, FeatureEncode, domain::Activation,
    nematic_fn,
};

pub struct Backpressure {
    pub queue_depth: f32,
    pub failures: f32,
}

impl FeatureEncode for Backpressure {
    const FEATURES: &'static [Feature] = &[
        Feature::range("queue_depth", 0.0, 1_000.0),
        Feature::range("consecutive_failures", 0.0, 10.0),
    ];

    fn write(&self, out: &mut [f32]) {
        out[0] = self.queue_depth;
        out[1] = self.failures;
    }
}

#[derive(Debug, PartialEq)]
pub struct Seconds(pub f32);

impl FeatureEncode for Seconds {
    const FEATURES: &'static [Feature] =
        &[Feature::range("seconds", 0.0, 60.0)];

    fn write(&self, out: &mut [f32]) {
        out[0] = self.0;
    }
}

impl FeatureDecode for Seconds {
    const ACTIVATION: Activation = Activation::Identity;

    fn read(out: &[f32]) -> Self {
        Self(out[0])
    }
}

#[nematic_fn(
    behavior = "Seconds to wait before retrying. Start at 1 second, add 4 seconds \
                per consecutive failure and 1 second per 50 queued jobs, and never \
                exceed 60 seconds.",
    eval_suite = [calm, storm]
)]
fn retry_delay(signal: Backpressure) -> Seconds;
// docs:end

fn case(queue_depth: f32, failures: f32) -> EvalCase<Backpressure, Seconds> {
    EvalCase::new(
        Backpressure {
            queue_depth,
            failures,
        },
        Seconds((1.0 + 4.0 * failures + queue_depth / 50.0).min(60.0)),
    )
}
fn calm() -> Vec<EvalCase<Backpressure, Seconds>> {
    vec![
        case(0.0, 0.0),
        case(100.0, 1.0),
        case(50.0, 2.0),
        case(300.0, 0.0),
    ]
}
fn storm() -> Vec<EvalCase<Backpressure, Seconds>> {
    vec![
        case(1000.0, 10.0),
        case(900.0, 5.0),
        case(500.0, 9.0),
        case(700.0, 3.0),
    ]
}

fn main() {
    let f = retry_delay::unfreeze().task();
    let task = Task::new(f.spec, f.eval_suite, f.laws).unwrap();
    let service = CompilationService {
        teacher: MockTeacher::new(1).with_rule("retry_delay", |r| {
            Seconds(
                (1.0 + 4.0 * r.number("consecutive_failures")
                    + r.number("queue_depth") / 50.0)
                    .min(60.0),
            )
        }),
        trainer: SimpleMlpTrainer {
            config: TrainerConfig {
                target_loss: 1e-4,
                ..Default::default()
            },
        },
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::new(),
        config: CompilationConfig::default(),
    };
    let o = pollster::block_on(service.compile(&task)).unwrap();
    println!("retry_delay: rounds {} labels {}", o.rounds, o.labels);
}
