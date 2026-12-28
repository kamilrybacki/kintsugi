# Nemalite

> A Rust library that turns a description, eval cases and laws into a neural network of a few hundred
> bytes and compiles it into the binary. To the rest of the code it is an ordinary function.

- It isn't on crates.io. Depend on `https://github.com/kamilrybacki/nemalite`.
- It was called Kintsugi before, with `#[neural_fn]` and `kintsugi.lock`.
- It works on a few numbers and flags, not on long texts or images.
- Training only exists in builds with the `tune` feature. `cargo nemalite` does it from the command line.
- Skills for coding agents: `/plugin install nemalite --marketplace kamilrybacki/nemalite` in Claude Code,
  `npx skills add kamilrybacki/nemalite` elsewhere.
