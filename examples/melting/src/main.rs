//! Heats a crystal until it melts: `cargo run --release -p melting`

use melting::atoms::Atoms;
use melting::order::{Surroundings, in_crystal};

fn main() {
    let mut atoms = Atoms::crystal(5, 0.95, 0.8, 7);
    println!("temperature  atoms in the crystal");
    for step in 0..=15 {
        let temperature = 0.8 + 0.08 * f64::from(step);
        atoms.run(400, temperature);
        let count = atoms.positions.len();
        let solid = (0..count)
            .filter(|&atom| in_crystal(Surroundings::of(&atoms, atom)))
            .count();
        let share = 100 * solid / count;
        println!(
            "{temperature:>11.2}  {:<50} {share}%",
            "#".repeat(share / 2)
        );
    }
}
