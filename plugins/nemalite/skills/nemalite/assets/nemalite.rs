//! `cargo nemalite`: labels, trains, checks and proves the nematic functions listed here.

use my_package::health::needs_attention;

fn main() -> std::process::ExitCode {
    compiler::cli::run([needs_attention::unfreeze().task()])
}
