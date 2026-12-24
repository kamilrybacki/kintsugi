use compiler::{adapters::*, domain::*, ports::*, services::*};
use triage::{Ticket, cascade::*};

fn main() {
    let declared = first_look::unfreeze().task();
    let task =
        Task::new(declared.spec, declared.eval_suite, declared.laws).unwrap();
    let service = CompilationService {
        teacher: MockTeacher::new(1).with_rule("first_look", |r| {
            let ticket = Ticket {
                error_rate: r.number("error_rate"),
                affected_users: r.number("affected_users"),
                mentions_outage: r.flag("mentions_outage"),
                is_billing: r.flag("is_billing"),
            };
            if by_the_book(ticket) {
                Answer::Yes
            } else {
                Answer::No
            }
        }),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::new(),
        config: CompilationConfig {
            initial_samples: 500,
            ..CompilationConfig::default()
        },
    };
    let outcome = pollster::block_on(service.compile(&task)).unwrap();
    println!("rounds {} labels {}", outcome.rounds, outcome.labels);

    // The same network without the option to be unsure.
    let mut rng = Rng::seeded(3);
    let cases = (0..1_000_000).map(|_| {
        let ticket = Ticket {
            error_rate: rng.between(0.0, 100.0),
            affected_users: rng.between(0.0, 10_000.0),
            mentions_outage: rng.unit() < 0.5,
            is_billing: rng.unit() < 0.3,
        };
        kintsugi::domain::RawCase {
            input: kintsugi::encoding::natural(&ticket),
            expected: vec![f32::from(by_the_book(ticket))],
        }
    });
    let suite = EvalSuite::new(&task.spec, cases).unwrap();
    let report = LocalEvalRunner::default().evaluate(
        &task.spec,
        &outcome.weights,
        &suite,
    );
    println!(
        "wrong without asking: {:.2}%",
        report.failures.len() as f32 / 1e4
    );
}
