//! `cargo kintsugi`: labels, trains, checks and proves the neural functions listed here.

use my_package::health::needs_attention;

fn main() -> std::process::ExitCode {
    compiler::cli::run([needs_attention::unfreeze().task()])
}
