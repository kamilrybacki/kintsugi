//! `cargo kintsugi`: labels, trains and checks the function of this example.

use concrete::mix::strong_enough;

fn main() -> std::process::ExitCode {
    compiler::cli::run([strong_enough::unfreeze().task()])
}
