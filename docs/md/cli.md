# Command line

`cargo kintsugi` labels, trains, checks and proves your functions. It needs no code of its own per function, and everything it does is stored in files you can review.

## Set it up

Your functions live in your crate, so the command does too. Merge this into `Cargo.toml`:

```toml
# Merge into the package's Cargo.toml. `kintsugi` on crates.io is an unrelated project.

[features]
tune = ["dep:compiler"]

[dependencies]
kintsugi = { git = "https://github.com/kamilrybacki/kintsugi" }
compiler = { git = "https://github.com/kamilrybacki/kintsugi", features = ["cli"], optional = true }

[[bin]]
name = "kintsugi"
required-features = ["tune"]
```

List your functions in `src/bin/kintsugi.rs`:

```rust
//! `cargo kintsugi`: labels, trains, checks and proves the neural functions listed here.

use my_package::health::needs_attention;

fn main() -> std::process::ExitCode {
    compiler::cli::run([needs_attention::unfreeze().task()])
}
```

Add the `build.rs` from the [quickstart](quickstart.md), and this to `.cargo/config.toml`:

```toml
# .cargo/config.toml, so that `cargo kintsugi status` works. In a workspace, add `--package <name>`.
[alias]
kintsugi = "run --quiet --release --features tune --bin kintsugi --"
```

The functions have to be in a library target (`src/lib.rs`), because a binary can't import from `main.rs`.

## From declaration to weights

```sh
cargo kintsugi sample needs_attention -n 150 > sample.csv
# fill in the last column
cargo kintsugi label needs_attention sample.csv
cargo kintsugi freeze needs_attention
```

`sample` prints inputs without an answer. Rows that a [law](laws.md) decides are filled in already. Who answers the rest is up to you: a person, a script that reads old decisions, or a language model with `cargo kintsugi ask`.

If the labels aren't enough, `freeze` stores nothing and tells you what to do next:

```text
my_package::health::needs_attention: not frozen
  150 labels
  problem: 1 of 7 eval cases fail
  problem: cpu=97 errors_per_minute=50 in_maintenance=false should give value=true, gives value=0.022
  next: cargo kintsugi sample needs_attention --near-failures
```

Here, 60 more labels close to the failing case were enough:

```text
my_package::health::needs_attention: frozen
  372 bytes, 210 labels, 7 of 7 eval cases pass, 1 of 1 law proven
  next: commit `.seams/` and `kintsugi.lock`
```

## Commands

| Command | What it does |
|---|---|
| `status` | shows the state of every function and the next step |
| `sample <function>` | prints inputs to label, `--near-failures` picks them close to failing cases |
| `label <function> <csv>` | records labels, newer ones replace older ones |
| `ask <function>` | has a [language model](teachers.md) label inputs, needs the feature `compiler/openai` |
| `freeze [function]` | trains, proves the laws and stores the weights |
| `check [function]` | fails unless labels, cases, laws and weights fit together, changes nothing |
| `prove [function]` | has [Lean](lean.md) confirm the laws |
| `watch` | draws how [shadow mode](shadow-mode.md#watch-it-learn) is going, live |
| `call <function> <values>` | tries one input: `call needs_attention 50 400 false` |

Without a function name, a command goes through all of them.

## In CI

```sh
cargo kintsugi check
```

It trains again from the recorded labels and compares the result with the committed weights, byte by byte. It also fails if the labels are missing, or if an eval case or a law no longer holds.

If your labels can't be in the repository, `--without-labels` checks only the cases and laws.

## In scripts

With `--json`, stdout is a single object. The exit code is 0 if everything is fine, 1 if a function isn't, and 2 if the command was wrong.
