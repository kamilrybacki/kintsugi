//! The whole life of a neural function: unfreeze, call, watch it learn, freeze, call.
//!
//! ```sh
//! cargo run --release --example shadow_tuning --features online-tuning
//! ```

mod support;

use std::error::Error;
use std::thread::sleep;
use std::time::Duration;

use compiler::adapters::MockTeacher;
use compiler::domain::{FeatureRow, Rng};
use support::{TicketFeatures, is_urgent, test_billing, test_outages};

/// Keep tuning past mere acceptance. A small eval suite is passed long before the network agrees
/// with the teacher on tickets the suite does not cover.
const TARGET_LOSS: f32 = 0.0005;
const MAX_CALLS: usize = 20_000;

/// Stands in for a language model that has read the behavior description.
fn teacher_rule(ticket: FeatureRow<'_>) -> bool {
    let widespread = ticket.flag("mentions_outage") && ticket.number("affected_users") > 2_500.0;
    let failing = ticket.number("error_rate") > 40.0;
    !ticket.flag("is_billing") && (widespread || failing)
}

fn incoming_ticket(rng: &mut Rng) -> TicketFeatures {
    TicketFeatures {
        error_rate: rng.between(0.0, 100.0),
        affected_users: rng.between(0.0, 10_000.0),
        mentions_outage: rng.unit() < 0.5,
        is_billing: rng.unit() < 0.3,
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    compiler::install(MockTeacher::new(7).with_rule("is_urgent", teacher_rule))?;

    println!("Calling is_urgent::unfreeze().call(ticket) on live traffic:\n");
    println!("samples  eval_loss  pass_rate  latency");
    let mut traffic = Rng::seeded(42);
    let mut next_report = 0;
    for _ in 0..MAX_CALLS {
        let output = is_urgent::unfreeze().call(incoming_ticket(&mut traffic));

        let stats = output.stats;
        let done = stats.pass_rate == 1.0 && stats.eval_loss <= TARGET_LOSS;
        if stats.samples >= next_report || done {
            println!(
                "{:>7}  {:>9.4}  {:>8.1}%  {:?}",
                stats.samples,
                stats.eval_loss,
                stats.pass_rate * 100.0,
                stats.latency
            );
            next_report = (stats.samples * 2).max(25);
        }
        if done {
            break;
        }
        // Tickets do not arrive back to back, which gives the background worker time to learn.
        sleep(Duration::from_millis(1));
    }

    is_urgent::freeze()?;
    println!("\nFrozen to .seams/artifacts/ and recorded in kintsugi.lock.");

    println!("Calling is_urgent(ticket) with the frozen weights:\n");
    for case in test_outages().into_iter().chain(test_billing()) {
        let answer = is_urgent(case.input);
        println!("  {:<5}  {:?}", answer, case.input);
        assert_eq!(
            answer, case.expected,
            "frozen weights passed the eval suite"
        );
    }

    println!("\nNow build it without any tuning code:");
    println!("  cargo run --release --example production --features frozen");
    Ok(())
}
