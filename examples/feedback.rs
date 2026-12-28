//! A function whose description has become wrong, and what it makes of being told so.
//!
//! ```sh
//! cargo run --release --example feedback --features online-tuning
//! ```

mod support;

use std::error::Error;
use std::thread::sleep;
use std::time::Duration;

use compiler::adapters::MockTeacher;
use compiler::domain::{FeatureRow, Rng};
use compiler::services::OnlineTuningConfig;
use support::{TicketFeatures, is_urgent};

/// What the description says: urgent from 40% failed requests or 2,500 users on.
fn as_described(ticket: FeatureRow<'_>) -> bool {
    let widespread = ticket.flag("mentions_outage") && ticket.number("affected_users") > 2_500.0;
    !ticket.flag("is_billing") && (widespread || ticket.number("error_rate") > 40.0)
}

/// What the people on call think of it by now: 30% are bad enough, but only from 4,000 users on.
fn in_truth(ticket: &TicketFeatures) -> bool {
    let widespread = ticket.mentions_outage && ticket.affected_users > 4_000.0;
    !ticket.is_billing && (widespread || ticket.error_rate > 30.0)
}

fn incoming_ticket(rng: &mut Rng) -> TicketFeatures {
    TicketFeatures {
        error_rate: rng.between(0.0, 100.0),
        affected_users: rng.between(0.0, 10_000.0),
        mentions_outage: rng.unit() < 0.5,
        is_billing: rng.unit() < 0.3,
    }
}

/// Learning happens on another thread, and takes about as long as it does with real tickets.
fn wait_for(samples: u64) {
    while is_urgent::unfreeze()
        .stats()
        .is_none_or(|stats| stats.samples < samples)
    {
        sleep(Duration::from_millis(1));
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let teacher = MockTeacher::new(7).with_rule("is_urgent", as_described);
    // docs:install
    let config = OnlineTuningConfig {
        // Whenever 100 more decisions have been judged, see whether that makes a better function.
        freeze_every: Some(100),
        // The teacher only knows the description, so it's no judge.
        judge_passes_at: 101,
        ..OnlineTuningConfig::default()
    };
    compiler::install_with(teacher, config)?;
    // docs:end

    let mut traffic = Rng::seeded(42);
    for learned in 1..=1_000 {
        is_urgent::unfreeze().call(incoming_ticket(&mut traffic));
        wait_for(learned);
    }
    println!("It has learned what the description says. Now it decides about real tickets.");
    println!("Somebody looks at one of five and says what would have been right.\n");
    println!("decisions  looked at  wrong in the last 1000");

    let (mut looked_at, mut wrong) = (0, 0);
    for count in 1..=6_000 {
        let ticket = incoming_ticket(&mut traffic);
        let right = in_truth(&ticket);
        let decision = is_urgent::decide(ticket);
        wrong += u32::from(decision.answer != right);
        if traffic.unit() < 0.2 {
            decision.should_have_been(right);
            looked_at += 1;
            wait_for(1_000 + looked_at);
        }
        if count % 1_000 == 0 {
            println!(
                "{count:>9}  {looked_at:>9}  {:>20.1}%",
                f64::from(wrong) / 10.0
            );
            wrong = 0;
        }
    }
    println!(
        "\nBilling tickets were never urgent in between. That's a law, and it was proven each time."
    );
    Ok(())
}
