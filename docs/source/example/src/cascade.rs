//! A network that knows when to hand over.

use crate::Ticket;
// docs:cascade
use nemalite::{
    Feature, FeatureDecode, FeatureEncode, domain::Activation, nematic_fn,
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

#[nematic_fn(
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

use nemalite::EvalCase;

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
