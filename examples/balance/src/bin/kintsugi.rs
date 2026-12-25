//! `cargo kintsugi`: labels, trains and checks the function of this example.

use balance::push_right;

fn main() -> std::process::ExitCode {
    compiler::cli::run([push_right::unfreeze().task()])
}
