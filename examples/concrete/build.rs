//! Rebuilds when weights are frozen for the first time, see the docs of `nematic_fn`.

fn main() {
    println!("cargo::rerun-if-changed=.nemalite");
}
