//! Follows two mixes as they harden: `cargo run --release -p concrete`

use concrete::mix::{Mix, advice, strong_enough};

fn main() {
    let ordinary = Mix {
        cement: 300.0,
        slag: 0.0,
        fly_ash: 0.0,
        water: 185.0,
        superplasticizer: 0.0,
        gravel: 1000.0,
        sand: 800.0,
        days: 1.0,
    };
    let rich = Mix {
        cement: 425.0,
        water: 160.0,
        superplasticizer: 9.0,
        ..ordinary
    };

    println!("Are 30 MPa reached?\n\n days  ordinary mix      rich mix");
    for days in [1.0, 2.0, 3.0, 7.0, 14.0, 28.0, 56.0, 90.0] {
        let show = |mix: Mix| {
            let mix = Mix { days, ..mix };
            format!("{:.2} {:?}", strong_enough(mix).0, advice(mix))
        };
        println!("{days:>5}  {:<16}  {}", show(ordinary), show(rich));
    }
}
