//! `cargo nemalite`: labels, trains and checks the functions of this example.

use worm::{turn_when_fed, turn_when_starved};

fn main() -> std::process::ExitCode {
    compiler::cli::run([
        turn_when_fed::unfreeze().task(),
        turn_when_starved::unfreeze().task(),
    ])
}
