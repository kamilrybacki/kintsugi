# Kintsugi

> A Rust library that turns a description, eval cases and laws into a neural network of a few hundred
> bytes and compiles it into the binary. To the rest of the code it is an ordinary function.

- `kintsugi` on crates.io is an unrelated project. Depend on `https://github.com/kamilrybacki/kintsugi`.
- It works on a few numbers and flags, not on long texts or images.
- Training only exists in builds with the `tune` feature. `cargo kintsugi` does it from the command line.
- Skills for coding agents: `/plugin install kintsugi --marketplace kamilrybacki/kintsugi` in Claude Code,
  `npx skills add kamilrybacki/kintsugi` elsewhere.
