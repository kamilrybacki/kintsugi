//! How often the first look is enough, and how often it is wrong.

use std::cell::Cell;

use triage::{Ticket, cascade::*};

fn main() {
    let (mut seed, total) = (7_u64, 1_000_000);
    let mut unit = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 40) as f32 / (1_u64 << 24) as f32
    };
    let asked = Cell::new(0);
    let mut wrong = 0;
    for _ in 0..total {
        let ticket = Ticket {
            error_rate: unit() * 100.0,
            affected_users: unit() * 10_000.0,
            mentions_outage: unit() < 0.5,
            is_billing: unit() < 0.3,
        };
        let truth = by_the_book(ticket);
        let ask_model = |ticket| {
            asked.set(asked.get() + 1);
            by_the_book(ticket)
        };
        // docs:cascade_call
        let urgent = is_urgent(ticket, ask_model);
        // docs:end
        wrong += u32::from(urgent != truth);
    }
    let share = |count: u32| f64::from(count) / f64::from(total) * 100.0;
    println!("asked the model for {:.2}%", share(asked.get()));
    println!("wrong with the cascade {:.3}%", share(wrong));
}
