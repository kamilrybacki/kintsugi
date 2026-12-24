use std::{thread::sleep, time::Duration};

use compiler::{adapters::MockTeacher, domain::Rng};
use triage::{Ticket, is_urgent};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Stands in for a language model, so this runs offline.
    compiler::install(MockTeacher::new(7).with_rule(
        "is_urgent",
        |ticket| {
            let widespread = ticket.flag("mentions_outage")
                && ticket.number("affected_users") > 2_500.0;
            let failing = ticket.number("error_rate") > 40.0;
            !ticket.flag("is_billing") && (widespread || failing)
        },
    ))?;

    let mut rng = Rng::seeded(42);
    for _ in 0..20_000 {
        // Use your live traffic here.
        let ticket = Ticket {
            error_rate: rng.between(0.0, 100.0),
            affected_users: rng.between(0.0, 10_000.0),
            mentions_outage: rng.unit() < 0.5,
            is_billing: rng.unit() < 0.3,
        };

        let answer = is_urgent::unfreeze().call(ticket);
        if answer.stats.pass_rate == 1.0 && answer.stats.eval_loss < 0.001 {
            println!("learned from {} tickets", answer.stats.samples);
            break;
        }
        sleep(Duration::from_millis(1));
    }

    is_urgent::freeze()?;
    Ok(())
}
