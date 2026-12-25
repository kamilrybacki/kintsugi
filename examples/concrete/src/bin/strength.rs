//! Learns from measured concrete and compares the network with a well-known formula.
//!
//! `strength labels <file>` prints labels as CSV for `cargo kintsugi label strong_enough -`.
//! `strength measure <file>` measures on mixes that weren't used for that.

use std::collections::BTreeMap;
use std::error::Error;

use concrete::mix::{Advice, Mix, REQUIRED, advice, strong_enough};
use kintsugi::encoding::{FeatureEncode, natural};

struct Test {
    mix: Mix,
    strength: f32,
    teach: bool,
}

fn load(file: &str) -> Result<Vec<Test>, Box<dyn Error>> {
    (std::fs::read_to_string(file)?.lines().skip(1))
        .map(|line| {
            let values = line
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<f32>, _>>()?;
            let [
                cement,
                slag,
                fly_ash,
                water,
                superplasticizer,
                gravel,
                sand,
                days,
                strength,
            ] = values[..]
            else {
                return Err(format!("nine numbers expected: {line}").into());
            };
            // The same mix was tested at several ages. All of its tests are used for the same thing.
            let recipe = line.rsplitn(3, ',').last().unwrap_or_default();
            let hash = (recipe.bytes()).fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
            Ok(Test {
                mix: Mix {
                    cement,
                    slag,
                    fly_ash,
                    water,
                    superplasticizer,
                    gravel,
                    sand,
                    days,
                },
                strength,
                teach: (hash >> 32) % 10 < 7,
            })
        })
        .collect()
}

fn labels(tests: &[Test]) {
    let mut labels = BTreeMap::<String, [usize; 2]>::new();
    let mut add = |mix: &Mix, strong: bool| {
        let values: Vec<_> = natural(mix).iter().map(f32::to_string).collect();
        labels.entry(values.join(",")).or_default()[usize::from(strong)] += 1;
    };
    for test in tests.iter().filter(|test| test.teach) {
        add(&test.mix, test.strength >= REQUIRED);
    }
    let names: Vec<_> = Mix::FEATURES.iter().map(|feature| feature.name).collect();
    println!("{},=yes", names.join(","));
    for (values, [weak, strong]) in labels {
        println!("{values},{}", u8::from(strong > weak));
    }
}

/// Abrams' law from 1918 with a term for the age: ln(strength) = a + b * water / binder + c * ln(days).
/// Finds a, b and c by least squares.
fn fit_abrams(tests: &[&Test]) -> impl Fn(&Mix) -> f64 {
    let terms = |mix: &Mix| {
        let binder = mix.cement + mix.slag + mix.fly_ash;
        [1.0, f64::from(mix.water / binder), f64::from(mix.days).ln()]
    };
    let mut system = [[0.0; 4]; 3];
    for test in tests {
        let x = terms(&test.mix);
        for row in 0..3 {
            for column in 0..3 {
                system[row][column] += x[row] * x[column];
            }
            system[row][3] += x[row] * f64::from(test.strength).ln();
        }
    }
    for pivot in 0..3 {
        for row in (0..3).filter(|&row| row != pivot) {
            let factor = system[row][pivot] / system[pivot][pivot];
            for column in 0..4 {
                system[row][column] -= factor * system[pivot][column];
            }
        }
    }
    let solution = [0, 1, 2].map(|row| system[row][3] / system[row][row]);
    move |mix| {
        terms(mix)
            .iter()
            .zip(solution)
            .map(|(x, s)| x * s)
            .sum::<f64>()
            .exp()
    }
}

fn measure(tests: &[Test]) {
    let (teach, unseen): (Vec<_>, Vec<_>) = tests.iter().partition(|test| test.teach);
    let formula = fit_abrams(&teach);
    let report = |name: &str, says: &dyn Fn(&Mix) -> bool| {
        let count = |strong: bool| {
            unseen
                .iter()
                .filter(|t| (t.strength >= REQUIRED) == strong && says(&t.mix) != strong)
                .count()
        };
        let (weak, strong) = (count(false), count(true));
        println!(
            "{name:<22}{:>4} of {} right, {weak:>2} weak ones called strong, {strong:>2} strong ones called weak",
            unseen.len() - weak - strong,
            unseen.len()
        );
    };
    report("28 days or older", &|mix| mix.days >= 28.0);
    report("Abrams' law, fitted", &|mix| {
        formula(mix) >= f64::from(REQUIRED)
    });
    report("network", &|mix| strong_enough(*mix).0 > 0.5);

    let sure: Vec<_> = unseen
        .iter()
        .filter(|test| advice(test.mix) != Advice::TestIt)
        .collect();
    let right = (sure.iter())
        .filter(|test| (advice(test.mix) == Advice::Strong) == (test.strength >= REQUIRED))
        .count();
    println!(
        "where it's sure       {right:>4} of {} right, {} samples to crush",
        sure.len(),
        unseen.len() - sure.len()
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["labels", file] => labels(&load(file)?),
        ["measure", file] => measure(&load(file)?),
        _ => return Err("usage: strength labels <file> | strength measure <file>".into()),
    }
    Ok(())
}
