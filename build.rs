//! Rebuilds when weights are frozen for the first time, see the docs of `neural_fn`.

fn main() {
    println!("cargo::rerun-if-changed=.seams");
}
