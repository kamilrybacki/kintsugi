use compiler::{adapters::*, domain::Task, services::*};
use nemalite::EvalCase;
use triage::Ticket;
// docs:route
use nemalite::law::{Law, is};
use nemalite::{
    Feature, FeatureDecode, FeatureEncode, domain::Activation, nematic_fn,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Queue {
    Billing,
    Infrastructure,
    Support,
}

const QUEUES: [Queue; 3] =
    [Queue::Billing, Queue::Infrastructure, Queue::Support];

impl FeatureEncode for Queue {
    const FEATURES: &'static [Feature] = &[
        Feature::flag("billing"),
        Feature::flag("infrastructure"),
        Feature::flag("support"),
    ];

    fn write(&self, out: &mut [f32]) {
        for (slot, queue) in out.iter_mut().zip(QUEUES) {
            *slot = f32::from(*self == queue);
        }
    }
}

impl FeatureDecode for Queue {
    const ACTIVATION: Activation = Activation::Sigmoid;

    /// Picks the most likely queue.
    fn read(out: &[f32]) -> Self {
        let best =
            (0..QUEUES.len()).max_by(|&a, &b| out[a].total_cmp(&out[b]));
        QUEUES[best.unwrap()]
    }
}

#[nematic_fn(
    behavior = "Picks the queue for a ticket. Billing tickets go to billing. \
                Tickets that mention an outage or have more than 20% failed \
                requests go to infrastructure. Everything else goes to support.",
    eval_suite = [routing],
    always = [billing_stays_in_billing]
)]
fn route(ticket: Ticket) -> Queue;

fn billing_stays_in_billing() -> Law<Queue> {
    Law::when(is("is_billing")).returns(Queue::Billing)
}
// docs:end

fn t(error_rate: f32, mentions_outage: bool, is_billing: bool) -> Ticket {
    Ticket {
        error_rate,
        affected_users: 900.0,
        mentions_outage,
        is_billing,
    }
}
fn routing() -> Vec<EvalCase<Ticket, Queue>> {
    vec![
        EvalCase::new(t(5.0, false, true), Queue::Billing),
        EvalCase::new(t(90.0, true, true), Queue::Billing),
        EvalCase::new(t(5.0, true, false), Queue::Infrastructure),
        EvalCase::new(t(50.0, false, false), Queue::Infrastructure),
        EvalCase::new(t(3.0, false, false), Queue::Support),
        EvalCase::new(t(10.0, false, false), Queue::Support),
    ]
}
fn main() {
    let f = route::unfreeze().task();
    let task = Task::new(f.spec, f.eval_suite, f.laws).unwrap();
    let service = CompilationService {
        teacher: MockTeacher::new(1).with_rule("route", |r| {
            if r.flag("is_billing") {
                Queue::Billing
            } else if r.flag("mentions_outage")
                || r.number("error_rate") > 20.0
            {
                Queue::Infrastructure
            } else {
                Queue::Support
            }
        }),
        trainer: SimpleMlpTrainer::default(),
        evaluator: LocalEvalRunner::default(),
        prover: BoundProver::default(),
        store: FsArtifactStore::new(),
        config: CompilationConfig::default(),
    };
    let o = pollster::block_on(service.compile(&task)).unwrap();
    println!("route: rounds {} labels {}", o.rounds, o.labels);
}
