pub mod cascade;

// docs:input
use nemalite::Features;

#[derive(Clone, Copy, Debug, Features)]
#[cfg_attr(feature = "serve", derive(serde::Deserialize))] // docs:skip
pub struct Ticket {
    /// Failed requests, in percent.
    #[range(0.0..=100.0)]
    pub error_rate: f32,
    #[range(0.0..=10_000.0)]
    pub affected_users: f32,
    pub mentions_outage: bool,
    pub is_billing: bool,
}

// docs:end
// docs:declaration
use nemalite::law::{Law, is};
use nemalite::nematic_fn;

#[nematic_fn(
    behavior = "Determines whether a support ticket is an urgent outage. \
                Billing tickets are never urgent. Any other ticket is urgent \
                if more than 40% of requests fail, or if it mentions an \
                outage and affects more than 2500 users.",
    eval_suite = [outages, billing],
    always = [never_for_billing]
)]
pub fn is_urgent(ticket: Ticket) -> bool;
// docs:end

// docs:law
fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}
// docs:end

// docs:suites
use nemalite::EvalCase;

const fn ticket(
    error_rate: f32,
    affected_users: f32,
    mentions_outage: bool,
    is_billing: bool,
) -> Ticket {
    Ticket {
        error_rate,
        affected_users,
        mentions_outage,
        is_billing,
    }
}

pub fn outages() -> Vec<EvalCase<Ticket, bool>> {
    vec![
        EvalCase::new(ticket(5.0, 8_000.0, true, false), true),
        EvalCase::new(ticket(60.0, 500.0, false, false), true),
        EvalCase::new(ticket(5.0, 500.0, true, false), false),
        EvalCase::new(ticket(5.0, 9_000.0, false, false), false),
    ]
}

pub fn billing() -> Vec<EvalCase<Ticket, bool>> {
    vec![
        EvalCase::new(ticket(5.0, 9_000.0, true, true), false),
        EvalCase::new(ticket(90.0, 9_000.0, true, true), false),
    ]
}

// docs:end

// docs:test
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_weights_still_pass() {
        for case in outages().into_iter().chain(billing()) {
            assert_eq!(
                is_urgent(case.input),
                case.expected,
                "{:?}",
                case.input
            );
        }
    }
}
