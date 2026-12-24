//! The same function in a production build: weights baked in, no tuning code, no teacher.
//!
//! Needs weights, so run `shadow_tuning` first.
//!
//! ```sh
//! cargo run --release --example production --features frozen
//! ```

mod support;

use std::hint::black_box;
use std::time::Instant;

use support::{is_urgent, test_billing, test_outages};

fn main() {
    let cases: Vec<_> = test_outages().into_iter().chain(test_billing()).collect();
    for case in &cases {
        assert_eq!(is_urgent(case.input), case.expected, "{:?}", case.input);
    }
    println!("{} of {} eval cases pass", cases.len(), cases.len());

    const CALLS: u32 = 10_000_000;
    let start = Instant::now();
    for case in cases.iter().cycle().take(CALLS as usize) {
        black_box(is_urgent(black_box(case.input)));
    }
    println!("{:?} per call", start.elapsed() / CALLS);
}
