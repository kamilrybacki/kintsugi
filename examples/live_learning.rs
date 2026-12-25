//! Learns while it runs, notices that its inputs change, and swaps in better weights by itself.
//!
//! ```sh
//! cargo run --release --example live_learning --features cli
//! cargo run --release --example live_learning --features cli -- watch   # in a second terminal
//! ```

mod support;

use std::error::Error;
use std::process::ExitCode;
use std::thread::sleep;
use std::time::Duration;

use compiler::adapters::MockTeacher;
use compiler::domain::{FeatureRow, Rng};
use compiler::services::OnlineTuningConfig;
use support::{TicketFeatures, is_urgent};

/// Tickets of all kinds until here, then nothing but borderline cases.
const ORDINARY: usize = 5_000;
const TICKETS: usize = 15_000;

/// Stands in for a language model that has read the behavior description.
fn teacher_rule(ticket: FeatureRow<'_>) -> bool {
    let widespread = ticket.flag("mentions_outage") && ticket.number("affected_users") > 2_500.0;
    let failing = ticket.number("error_rate") > 40.0;
    !ticket.flag("is_billing") && (widespread || failing)
}

fn ordinary_ticket(rng: &mut Rng) -> TicketFeatures {
    TicketFeatures {
        error_rate: rng.between(0.0, 100.0),
        affected_users: rng.between(0.0, 10_000.0),
        mentions_outage: rng.unit() < 0.5,
        is_billing: rng.unit() < 0.3,
    }
}

fn borderline_ticket(rng: &mut Rng) -> TicketFeatures {
    TicketFeatures {
        error_rate: rng.between(34.0, 46.0),
        affected_users: rng.between(1_500.0, 3_500.0),
        mentions_outage: rng.unit() < 0.5,
        is_billing: false,
    }
}

fn learn() -> Result<(), Box<dyn Error>> {
    compiler::install_with(
        MockTeacher::new(7).with_rule("is_urgent", teacher_rule),
        OnlineTuningConfig {
            freeze_every: Some(1_000),
            record_progress: true,
            ..OnlineTuningConfig::default()
        },
    )?;

    println!("samples  agreement  eval_loss");
    let mut traffic = Rng::seeded(42);
    let mut next_report = 0;
    for index in 0..TICKETS {
        let ticket = if index < ORDINARY {
            ordinary_ticket(&mut traffic)
        } else {
            borderline_ticket(&mut traffic)
        };
        if index == ORDINARY {
            println!("         from here on, only borderline tickets");
        }

        let stats = is_urgent::unfreeze().call(ticket).stats;
        if stats.samples >= next_report {
            let agreement = stats.agreement.unwrap_or_default() * 100.0;
            println!(
                "{:>7}  {agreement:>8.1}%  {:>9.4}",
                stats.samples, stats.eval_loss
            );
            next_report += 500;
        }
        // Tickets do not arrive back to back, which gives the background worker time to learn.
        sleep(Duration::from_millis(2));
    }
    Ok(())
}

fn main() -> ExitCode {
    if std::env::args().len() > 1 {
        // The usual command line, for `watch` and everything else.
        return compiler::cli::run([is_urgent::unfreeze().task()]);
    }
    match learn() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
