use triage::{Ticket, is_urgent};

#[unsafe(no_mangle)]
pub extern "C" fn urgent(
    error_rate: f32,
    affected_users: f32,
    mentions_outage: bool,
    is_billing: bool,
) -> bool {
    is_urgent(Ticket {
        error_rate,
        affected_users,
        mentions_outage,
        is_billing,
    })
}
