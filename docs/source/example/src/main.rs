use triage::{Ticket, is_urgent};

fn main() {
    let ticket = Ticket {
        error_rate: 62.0,
        affected_users: 340.0,
        mentions_outage: false,
        is_billing: false,
    };
    if is_urgent(ticket) {
        println!("Wake someone up.");
    }
}
