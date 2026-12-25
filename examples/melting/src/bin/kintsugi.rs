//! `cargo kintsugi`: labels, trains and checks the function of this example.

use melting::order::in_crystal;

fn main() -> std::process::ExitCode {
    compiler::cli::run([in_crystal::unfreeze().task()])
}
