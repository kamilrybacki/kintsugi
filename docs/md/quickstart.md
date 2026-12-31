# Quickstart

Try the complete [ticket classifier](https://github.com/kamilrybacki/nemalite/tree/main/docs/source/example) with Git and a recent stable Rust toolchain. The first run downloads the dependencies. Training uses a local teacher and needs no API key.

```sh
git clone --depth 1 https://github.com/kamilrybacki/nemalite.git
cd nemalite/docs/source/example
cargo run --release --bin tune --features tune
cargo run --release
```

The first command with Cargo trains and verifies the network. The second builds the application without the trainer and prints `Wake someone up.` for a simulated outage.

To build it yourself, start in an empty directory and follow the steps below.

> Nemalite is a proof of concept and isn't on crates.io. Depend on the repository instead.

## Add the dependencies

`nemalite` goes into every build. `compiler` does the training and only comes along with the `tune` feature.

```toml
# Cargo.toml
[package]
name = "triage"
version = "0.1.0"
edition = "2024"
default-run = "triage"

[features]
tune = ["compiler/online-tuning", "compiler/openai", "dep:compiler"]

[dependencies]
nemalite = { git = "https://github.com/kamilrybacki/nemalite" }
compiler = { git = "https://github.com/kamilrybacki/nemalite", optional = true }

[[bin]]
name = "tune"
required-features = ["tune"]
```

Cargo won't notice on its own when the first weights show up. This build script fixes that:

```rust
// build.rs
fn main() {
    println!("cargo::rerun-if-changed=.nemalite");
}
```

## Describe the input

The teacher sees these names and ranges, so pick names a colleague would understand. Write the values as they are, in percent or users. The library does the scaling.

```rust
// src/lib.rs
use nemalite::Features;

#[derive(Clone, Copy, Debug, Features)]
pub struct Ticket {
    /// Failed requests, in percent.
    #[range(0.0..=100.0)]
    pub error_rate: f32,
    #[range(0.0..=10_000.0)]
    pub affected_users: f32,
    pub mentions_outage: bool,
    pub is_billing: bool,
}
```

## Declare the function

```rust
use nemalite::law::{Law, is};
use nemalite::nematic_fn;

#[nematic_fn(
    behavior = "Determines whether a support ticket is an urgent outage. \
                Billing tickets are never urgent. Any other ticket is urgent \
                if more than 40% of requests fail, or if it mentions an \
                outage and affects more than 2500 users.",
    eval_suite = [outages, billing],
    always = [never_for_billing]
)]
pub fn is_urgent(ticket: Ticket) -> bool;
```

A language model only knows what the description says. If your eval cases expect 40%, write 40%.

## Write a law

A law has to hold for every ticket there could ever be, including the ones your tests don't cover. Nemalite proves it before it lets you ship.

```rust
fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}
```

## Write the eval suites

An eval suite is a normal function that returns cases. They're only used to score the network, never to train it. All of them have to pass.

```rust
use nemalite::EvalCase;

const fn ticket(
    error_rate: f32,
    affected_users: f32,
    mentions_outage: bool,
    is_billing: bool,
) -> Ticket {
    Ticket {
        error_rate,
        affected_users,
        mentions_outage,
        is_billing,
    }
}

pub fn outages() -> Vec<EvalCase<Ticket, bool>> {
    vec![
        EvalCase::new(ticket(5.0, 8_000.0, true, false), true),
        EvalCase::new(ticket(60.0, 500.0, false, false), true),
        EvalCase::new(ticket(5.0, 500.0, true, false), false),
        EvalCase::new(ticket(5.0, 9_000.0, false, false), false),
    ]
}

pub fn billing() -> Vec<EvalCase<Ticket, bool>> {
    vec![
        EvalCase::new(ticket(5.0, 9_000.0, true, true), false),
        EvalCase::new(ticket(90.0, 9_000.0, true, true), false),
    ]
}
```

## Tune and freeze

`MockTeacher` answers from a rule you write yourself, so this runs offline and takes a few seconds. Once it works, swap in a [language model](teachers.md).

```rust
// src/bin/tune.rs
use std::{thread::sleep, time::Duration};

use compiler::{adapters::MockTeacher, domain::Rng};
use triage::{Ticket, is_urgent};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Stands in for a language model, so this runs offline.
    compiler::install(MockTeacher::new(7).with_rule(
        "is_urgent",
        |ticket| {
            let widespread = ticket.flag("mentions_outage")
                && ticket.number("affected_users") > 2_500.0;
            let failing = ticket.number("error_rate") > 40.0;
            !ticket.flag("is_billing") && (widespread || failing)
        },
    ))?;

    let mut rng = Rng::seeded(42);
    for _ in 0..20_000 {
        // Use your live traffic here.
        let ticket = Ticket {
            error_rate: rng.between(0.0, 100.0),
            affected_users: rng.between(0.0, 10_000.0),
            mentions_outage: rng.unit() < 0.5,
            is_billing: rng.unit() < 0.3,
        };

        let answer = is_urgent::unfreeze().call(ticket);
        if answer.stats.pass_rate == 1.0 && answer.stats.eval_loss < 0.001 {
            println!("learned from {} tickets", answer.stats.samples);
            break;
        }
        sleep(Duration::from_millis(1));
    }

    is_urgent::freeze()?;
    Ok(())
}
```

```sh
cargo run --release --bin tune --features tune
# learned from 175 tickets
```

You now have a weight file in `.nemalite/artifacts/` and an entry in `nemalite.lock`. Commit both.

## Use it

```rust
// src/main.rs
use triage::{Ticket, is_urgent};

fn main() {
    let ticket = Ticket {
        error_rate: 62.0,
        affected_users: 340.0,
        mentions_outage: false,
        is_billing: false,
    };
    if is_urgent(ticket) {
        println!("Wake someone up.");
    }
}
```

```sh
cargo run --release
# Wake someone up.
```

There's no teacher and no training code in this build. Try calling `is_urgent::unfreeze()` here: it won't compile.

## Add a test

If you add cases to a suite later, nothing forces you to retrain. This unit test will:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_weights_still_pass() {
        for case in outages().into_iter().chain(billing()) {
            assert_eq!(
                is_urgent(case.input),
                case.expected,
                "{:?}",
                case.input
            );
        }
    }
}
```
