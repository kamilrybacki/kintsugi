//! A network that knows when to hand over.

use crate::Ticket;
// docs:cascade
use kintsugi::{
    Feature, FeatureDecode, FeatureEncode, domain::Activation, neural_fn,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Answer {
    Yes,
    No,
    Unsure,
}

impl FeatureEncode for Answer {
    const FEATURES: &'static [Feature] = &[Feature::flag("urgent")];

    /// For eval cases, which only ever expect a yes or a no.
    fn write(&self, out: &mut [f32]) {
        out[0] = f32::from(*self == Answer::Yes);
    }
}

impl FeatureDecode for Answer {
    const ACTIVATION: Activation = Activation::Sigmoid;

    fn read(out: &[f32]) -> Self {
        match out[0] {
            p if p > 0.95 => Answer::Yes,
            p if p < 0.05 => Answer::No,
            _ => Answer::Unsure,
        }
    }
}

#[neural_fn(
    behavior = "Determines whether a support ticket is an urgent outage. \
                Billing tickets are never urgent. Any other ticket is urgent \
                if more than 40% of requests fail, or if it mentions an \
                outage and affects more than 2500 users.",
    eval_suite = [clear_cases]
)]
pub fn first_look(ticket: Ticket) -> Answer;

pub fn is_urgent(ticket: Ticket, ask: impl Fn(Ticket) -> bool) -> bool {
    match first_look(ticket) {
        Answer::Yes => true,
        Answer::No => false,
        Answer::Unsure => ask(ticket),
    }
}
// docs:end

use kintsugi::EvalCase;

pub fn clear_cases() -> Vec<EvalCase<Ticket, Answer>> {
    crate::outages()
        .into_iter()
        .chain(crate::billing())
        .map(|case| {
            let expected = if case.expected {
                Answer::Yes
            } else {
                Answer::No
            };
            EvalCase::new(case.input, expected)
        })
        .collect()
}

/// What the behavior says, as code. Stands in for the model.
pub fn by_the_book(ticket: Ticket) -> bool {
    !ticket.is_billing
        && (ticket.error_rate > 40.0
            || ticket.mentions_outage && ticket.affected_users > 2_500.0)
}

#[cfg(all(test, feature = "tune"))]
mod tests {
    // docs:reproduce
    use compiler::{adapters::*, domain::Task, ports::*, services::*};

    #[test]
    fn weights_match_their_labels() {
        let declared = super::first_look::unfreeze().task();
        let task =
            Task::new(declared.spec, declared.eval_suite, declared.laws)
                .unwrap();
        let store = FsArtifactStore::new();

        let labels = store.load_labels(&task.spec).unwrap();
        let builder = Builder {
            trainer: &SimpleMlpTrainer::default(),
            evaluator: &LocalEvalRunner::default(),
            prover: &BoundProver::default(),
            config: BuildConfig::default(),
        };
        let rebuilt = builder.build(&task, &labels).unwrap();

        assert_eq!(Some(rebuilt), store.load(&task.spec).unwrap());
    }
    // docs:end
}
