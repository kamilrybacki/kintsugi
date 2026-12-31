# Command line

`cargo nemalite` labels, trains, checks and proves your functions. It needs no code of its own per function, and everything it does is stored in files you can review.

## Set it up

Your functions live in your crate, so the command does too. Merge this into `Cargo.toml`:

```toml
# Merge into the package's Cargo.toml. `nemalite` on crates.io is an unrelated project.

[features]
tune = ["dep:compiler"]

[dependencies]
nemalite = { git = "https://github.com/kamilrybacki/nemalite" }
compiler = { git = "https://github.com/kamilrybacki/nemalite", features = ["cli"], optional = true }

[[bin]]
name = "nemalite"
required-features = ["tune"]
```

List your functions in `src/bin/nemalite.rs`:

```rust
//! `cargo nemalite`: labels, trains, checks and proves the nematic functions listed here.

use my_package::health::needs_attention;

fn main() -> std::process::ExitCode {
    compiler::cli::run([needs_attention::unfreeze().task()])
}
```

Add the `build.rs` from the [quickstart](quickstart.md), and this to `.cargo/config.toml`:

```toml
# .cargo/config.toml, so that `cargo nemalite status` works. In a workspace, add `--package <name>`.
[alias]
nemalite = "run --quiet --release --features tune --bin nemalite --"
```

The functions have to be in a library target (`src/lib.rs`), because a binary can't import from `main.rs`.

## From declaration to weights

```sh
cargo nemalite sample needs_attention -n 150 > sample.csv
# fill in the last column
cargo nemalite label needs_attention sample.csv
cargo nemalite freeze needs_attention
```

`sample` prints inputs without an answer. Rows that a [law](laws.md) decides are filled in already. Who answers the rest is up to you: a person, a script that reads old decisions, or a language model with `cargo nemalite ask`.

If the labels aren't enough, `freeze` stores nothing and tells you what to do next:

```text
my_package::health::needs_attention: not frozen
  150 labels
  problem: 1 of 7 eval cases fail
  problem: cpu=97 errors_per_minute=50 in_maintenance=false should give value=true, gives value=0.022
  next: cargo nemalite sample needs_attention --near-failures
```

Here, 60 more labels close to the failing case were enough:

```text
my_package::health::needs_attention: frozen
  372 bytes, 210 labels, 7 of 7 eval cases pass, 1 of 1 law proven
  next: commit `.nemalite/` and `nemalite.lock`
```

## Commands

| Command | What it does |
|---|---|
| `status` | shows the state of every function and the next step |
| `sample <function>` | prints inputs to label, `--near-failures` picks them close to failing cases |
| `label <function> <csv>` | records labels, newer ones replace older ones. With `--replace`, all others are forgotten. `--by person` says who has labelled, and `--from mail` [where they are from](goals.md#labels-that-belong-together) |
| `labels <function>` | prints the recorded labels |
| `learn <function> <log>` | turns what became of [decisions](feedback.md) into labels |
| `review <function> <log>` | prints decisions that a person should look at |
| `judge <function> <log>` | has a language model judge open decisions, needs the feature `compiler/openai` |
| `ask <function>` | has a [language model](teachers.md) label inputs, needs the feature `compiler/openai` |
| `freeze [function]` | trains, proves the laws and stores the weights |
| `check [function]` | fails unless labels, cases, laws and weights fit together, changes nothing |
| `prove [function]` | has [Lean](lean.md) confirm the laws |
| `watch` | draws how [shadow mode](shadow-mode.md#watch-it-learn) is going, live |
| `call <function> <values>` | tries one input: `call needs_attention 50 400 false` |
| `key` | makes a key for [sealed](sealed.md) functions, needs the feature `compiler/sealed` |

Without a function name, a command goes through all of them.

## In CI

```sh
cargo nemalite check
```

It trains again from the recorded labels and compares the result with the committed weights, byte by byte. It also fails if the labels are missing, or if an eval case or a law no longer holds.

If your labels can't be in the repository, `--without-labels` checks only the cases and laws. Or [seal](sealed.md) them.

## In scripts

With `--json`, stdout is a single object. The exit code is 0 if everything is fine, 1 if a function isn't, and 2 if the command was wrong.
