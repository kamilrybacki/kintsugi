//! Where the labels come from: atoms of whole crystals and whole liquids.
//!
//! `simulate labels` prints labels as CSV for `cargo kintsugi label in_crystal -`.
//! `simulate measure` tries the function on new simulations at other temperatures.

use std::collections::BTreeMap;

use kintsugi::encoding::{FeatureEncode, natural};
use melting::atoms::Atoms;
use melting::order::{Surroundings, in_crystal};

/// Both have the same density and temperature, so counting neighbours doesn't help.
const DENSITY: f64 = 0.95;

/// Seeds and temperatures to learn from. The measurement uses others.
const TEACH: [(u64, f64); 3] = [(1, 0.7), (2, 0.85), (3, 1.0)];

fn samples(temperature: f64, crystal: bool, seed: u64, frames: usize) -> Vec<Surroundings> {
    let mut atoms = Atoms::crystal(5, DENSITY, temperature, seed);
    let start = atoms.clone();
    if !crystal {
        atoms.run(1500, 3.0);
    }
    atoms.run(1500, temperature);
    let mut found = Vec::new();
    for _ in 0..frames {
        atoms.run(200, temperature);
        found.extend((0..atoms.positions.len()).map(|atom| Surroundings::of(&atoms, atom)));
    }
    // In a crystal, atoms stay near their places. Otherwise it has melted, and the labels would be wrong.
    let moved = atoms.moved_since(&start);
    assert_eq!(
        crystal,
        moved < 0.5,
        "at {temperature}, atoms moved by {moved}"
    );
    found
}

fn labels() {
    let mut labels = BTreeMap::<String, [usize; 2]>::new();
    for (seed, temperature) in TEACH {
        for crystal in [false, true] {
            for surroundings in samples(temperature, crystal, seed, 2) {
                let values: Vec<_> = natural(&surroundings).iter().map(f32::to_string).collect();
                labels.entry(values.join(",")).or_default()[usize::from(crystal)] += 1;
            }
        }
    }
    let names: Vec<_> = Surroundings::FEATURES
        .iter()
        .map(|feature| feature.name)
        .collect();
    println!("{},=value", names.join(","));
    for (values, [liquid, solid]) in labels {
        println!("{values},{}", u8::from(solid > liquid));
    }
}

/// The threshold on one number that separates crystal and liquid best.
fn best_threshold(
    liquid: &[Surroundings],
    crystal: &[Surroundings],
    number: fn(&Surroundings) -> f32,
) -> f32 {
    let mut candidates: Vec<_> = liquid.iter().chain(crystal).map(number).collect();
    candidates.sort_by(f32::total_cmp);
    candidates.dedup();
    let right = |limit: f32| {
        crystal.iter().filter(|s| number(s) >= limit).count()
            + liquid.iter().filter(|s| number(s) < limit).count()
    };
    let step = candidates.len().div_ceil(200);
    (candidates.into_iter().step_by(step))
        .max_by_key(|&limit| right(limit))
        .unwrap_or(0.0)
}

fn measure() {
    let mut known = [Vec::new(), Vec::new()];
    for (seed, temperature) in TEACH {
        for (crystal, all) in [false, true].into_iter().zip(&mut known) {
            all.extend(samples(temperature, crystal, seed, 2));
        }
    }
    let [liquid, crystal] = &known;
    let temperatures = [0.65, 0.75, 0.9, 1.05];
    let runs: Vec<_> = (100..)
        .zip(temperatures)
        .map(|(seed, temperature)| {
            [false, true].map(|crystal| samples(temperature, crystal, seed, 5))
        })
        .collect();

    print!("{:<30}", "temperature");
    temperatures.iter().for_each(|t| print!("{t:>8.2}"));
    println!();
    let report = |name: &str, rule: &dyn Fn(&Surroundings) -> bool| {
        print!("{name:<30}");
        for [liquid, crystal] in &runs {
            let right = liquid.iter().filter(|s| !rule(s)).count()
                + crystal.iter().filter(|s| rule(s)).count();
            print!(
                "{:>7.1}%",
                100.0 * right as f32 / (liquid.len() + crystal.len()) as f32
            );
        }
        println!();
    };
    type Number = fn(&Surroundings) -> f32;
    let numbers: [(&str, Number); 4] = [
        ("neighbours close by", |s| -(s.close - 12.0).abs()),
        ("gap after the twelfth", |s| s.gap),
        ("opposite pairs", |s| s.opposite),
        ("odd angles", |s| -s.odd),
    ];
    for (name, number) in numbers {
        let limit = best_threshold(liquid, crystal, number);
        report(name, &|s| number(s) >= limit);
    }
    report("network", &|s| in_crystal(*s));
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("labels") => labels(),
        Some("measure") => measure(),
        _ => eprintln!("usage: simulate labels | simulate measure"),
    }
}
