//! The nematic function both examples share, declared the way an application would do it.

use nemalite::law::{Law, is};
use nemalite::{EvalCase, Features, nematic_fn};

#[derive(Clone, Copy, Debug, Features)]
pub(crate) struct TicketFeatures {
    /// Failed requests in percent.
    #[range(0.0..=100.0)]
    pub(crate) error_rate: f32,
    #[range(0.0..=10_000.0)]
    pub(crate) affected_users: f32,
    /// The text mentions an outage or downtime.
    pub(crate) mentions_outage: bool,
    pub(crate) is_billing: bool,
}

#[nematic_fn(
    behavior = "Determines whether a support ticket is an urgent infrastructure outage.",
    eval_suite = [test_outages, test_billing],
    always = [never_for_billing]
)]
pub(crate) fn is_urgent(input: TicketFeatures) -> bool;

fn ticket(
    error_rate: f32,
    affected_users: f32,
    mentions_outage: bool,
    is_billing: bool,
) -> TicketFeatures {
    TicketFeatures {
        error_rate,
        affected_users,
        mentions_outage,
        is_billing,
    }
}

/// Proven for every possible ticket before weights can be frozen.
pub(crate) fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}

/// Outages are urgent if many users are affected or most requests fail.
pub(crate) fn test_outages() -> Vec<EvalCase<TicketFeatures, bool>> {
    vec![
        EvalCase::new(ticket(5.0, 8_000.0, true, false), true),
        EvalCase::new(ticket(20.0, 5_000.0, true, false), true),
        EvalCase::new(ticket(60.0, 500.0, false, false), true),
        EvalCase::new(ticket(95.0, 9_500.0, true, false), true),
        EvalCase::new(ticket(80.0, 100.0, true, false), true),
        EvalCase::new(ticket(5.0, 500.0, true, false), false),
        EvalCase::new(ticket(5.0, 9_000.0, false, false), false),
        EvalCase::new(ticket(15.0, 1_000.0, false, false), false),
        EvalCase::new(ticket(0.0, 0.0, false, false), false),
    ]
}

/// Billing tickets are never urgent, no matter how dramatic they sound.
pub(crate) fn test_billing() -> Vec<EvalCase<TicketFeatures, bool>> {
    vec![
        EvalCase::new(ticket(0.0, 1.0, false, true), false),
        EvalCase::new(ticket(5.0, 9_000.0, true, true), false),
        EvalCase::new(ticket(90.0, 9_000.0, true, true), false),
        EvalCase::new(ticket(70.0, 2_000.0, false, true), false),
        EvalCase::new(ticket(30.0, 6_000.0, false, true), false),
    ]
}
