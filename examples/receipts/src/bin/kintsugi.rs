//! `cargo kintsugi`: labels, trains and checks the functions of this example.

use receipts::decisions::{looks_like_total, names_the_shop, needs_a_look, part_of_address};

fn main() -> std::process::ExitCode {
    compiler::cli::run([
        names_the_shop::unfreeze().task(),
        part_of_address::unfreeze().task(),
        looks_like_total::unfreeze().task(),
        needs_a_look::unfreeze().task(),
    ])
}
