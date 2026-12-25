//! Where the labels come from, and a comparison.
//!
//! `race labels` prints labels as CSV for `cargo kintsugi label push_right -`.
//! `race measure` lets the planner, the network and simple rules balance the same poles.
//! `race record` prints one run of the network as CSV.

use std::hint::black_box;
use std::time::Instant;

use balance::cart::{Cart, RATE};
use balance::{planner, push_right};
use kintsugi::encoding::{FeatureEncode, natural};

/// Small and repeatable, good enough to shove poles.
struct Dice(u64);

impl Dice {
    /// Evenly spread between -1 and 1.
    fn roll(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((bits ^ (bits >> 31)) >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

/// Seconds between two shoves.
const PAUSE: usize = 2;

/// Balances for a minute. Every two seconds somebody shoves the pole by up to `shove` degrees per
/// second. Returns how long it stayed up.
fn run(
    seed: u64,
    shove: f32,
    mut decide: impl FnMut(Cart) -> bool,
    mut see: impl FnMut(Cart),
) -> f32 {
    let mut dice = Dice(seed);
    let mut cart = Cart {
        position: dice.roll(),
        lean: 5.0 * dice.roll(),
        ..Cart::default()
    };
    let steps = 60 * RATE as usize;
    for step in 0..steps {
        if step % (PAUSE * RATE as usize) == 0 {
            cart.falling += shove * dice.roll();
        }
        see(cart);
        cart = cart.pushed(decide(cart));
        if !cart.is_up() {
            return step as f32 / RATE;
        }
    }
    60.0
}

fn labels() {
    let names: Vec<_> = Cart::FEATURES.iter().map(|feature| feature.name).collect();
    println!("{},=value", names.join(","));
    for seed in 0..12 {
        let mut dice = Dice(1_000 + seed);
        let mut step = 0;
        let mut seen = Vec::new();
        // Now and then it does something else, to get into situations it would avoid.
        let decide = |cart| match dice.roll() > 0.7 {
            true => dice.roll() > 0.0,
            false => planner::push_right(cart),
        };
        run(seed, 90.0, decide, |cart| {
            step += 1;
            if step % 5 == 0 {
                seen.push(cart);
            }
        });
        for cart in seen.into_iter().filter(|&cart| planner::can_save(cart)) {
            let values: Vec<_> = natural(&cart).iter().map(f32::to_string).collect();
            println!("{},{}", values.join(","), planner::push_right(cart));
        }
    }
}

fn measure() {
    type Rule = fn(Cart) -> bool;
    let rules: [(&str, Rule); 5] = [
        ("where it leans", |cart| cart.lean > 0.0),
        ("where it will lean", |cart| {
            cart.lean + 0.2 * cart.falling > 0.0
        }),
        // Fitted to the same labels with a logistic regression.
        ("weighted sum of all four", |cart| {
            1.32 * cart.position + 2.07 * cart.speed + cart.lean + 0.193 * cart.falling > 0.0
        }),
        ("planner", planner::push_right),
        ("network", push_right),
    ];
    println!(
        "{:<26}{:>7}{:>7}{:>7}{:>19}",
        "shoves of up to", "40°/s", "60°/s", "80°/s", "time per decision"
    );
    for (name, rule) in rules {
        print!("{name:<26}");
        for shove in [40.0, 60.0, 80.0] {
            let up = (0..100).filter(|seed| run(10_000 + seed, shove, rule, |_| ()) >= 60.0);
            print!("{:>6}%", up.count());
        }
        let mut carts = Vec::new();
        run(77, 40.0, planner::push_right, |cart| carts.push(cart));
        let started = Instant::now();
        let mut rounds = 0_u32;
        while started.elapsed().as_millis() < 300 {
            for &cart in &carts[..200] {
                black_box(rule(black_box(cart)));
            }
            rounds += 200;
        }
        let each = started.elapsed().as_nanos() as f64 / f64::from(rounds);
        println!("{each:>16.0} ns");
    }
}

fn record() {
    run(10_007, 80.0, push_right, |cart| {
        let values: Vec<_> = natural(&cart).iter().map(f32::to_string).collect();
        println!("{},{}", values.join(","), push_right(cart));
    });
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("labels") => labels(),
        Some("measure") => measure(),
        Some("record") => record(),
        _ => eprintln!("usage: race labels | race measure | race record"),
    }
}
