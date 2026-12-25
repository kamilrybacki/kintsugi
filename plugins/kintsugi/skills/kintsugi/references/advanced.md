<!-- Generated from docs/source/content.md, see https://kamilrybacki.github.io/kintsugi/#advanced -->

# Advanced examples

However a network was trained or checked, the rest of your code only sees a function. That's why most of these examples start with the call.

The numbers on this page were measured with the code you see. The complete programs are in [docs/source/example](https://github.com/kamilrybacki/kintsugi/tree/main/docs/source/example).

## Several functions in one program

[examples/receipts](https://github.com/kamilrybacki/kintsugi/tree/main/examples/receipts) reads scanned receipts. Ordinary code finds rows, dates and amounts. Four networks decide the rest:

| Function | Question | Bytes |
|---|---|---|
| `names_the_shop` | Is this the name of the shop? | 660 |
| `part_of_address` | Does this belong to its address? | 356 |
| `looks_like_total` | Was this amount paid in the end? | 1332 |
| `needs_a_look` | Should a person check the result? | 180 |

They learned from 488 public receipts. These are the results on 138 receipts from 46 shops they have never seen:

| | Simple rule | Network |
|---|---|---|
| Total | 92 (last row that says "total") | 134 |
| Name of the shop | 113 (first row) | 126 |

The last function builds on the others. It sees how sure they were and whether the simple rule agrees with them. Of the receipts it lets through, shop, date and total are right on 93%. A receipt without a date or total always goes to a person, but that's a line of ordinary code.

## Ask the model only when unsure

```rust
let urgent = is_urgent(ticket, ask_model);
```

A function that returns `bool` has to guess when a ticket is close to the boundary. Give it a third answer and it can pass those tickets on.

```rust
use kintsugi::{
    Feature, FeatureDecode, FeatureEncode, domain::Activation, neural_fn,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Answer {
    Yes,
    No,
    Unsure,
}

impl FeatureEncode for Answer {
    const FEATURES: &'static [Feature] = &[Feature::flag("urgent")];

    /// For eval cases, which only ever expect a yes or a no.
    fn write(&self, out: &mut [f32]) {
        out[0] = f32::from(*self == Answer::Yes);
    }
}

impl FeatureDecode for Answer {
    const ACTIVATION: Activation = Activation::Sigmoid;

    fn read(out: &[f32]) -> Self {
        match out[0] {
            p if p > 0.95 => Answer::Yes,
            p if p < 0.05 => Answer::No,
            _ => Answer::Unsure,
        }
    }
}

#[neural_fn(
    behavior = "Determines whether a support ticket is an urgent outage. \
                Billing tickets are never urgent. Any other ticket is urgent \
                if more than 40% of requests fail, or if it mentions an \
                outage and affects more than 2500 users.",
    eval_suite = [clear_cases]
)]
pub fn first_look(ticket: Ticket) -> Answer;

pub fn is_urgent(ticket: Ticket, ask: impl Fn(Ticket) -> bool) -> bool {
    match first_look(ticket) {
        Answer::Yes => true,
        Answer::No => false,
        Answer::Unsure => ask(ticket),
    }
}
```

An eval case passes if the probability is on the right side of 0.5, so nothing changes for the suite. This is what a million random tickets look like after training on 500 labels:

| Output | Wrong answers | Asks the model |
|---|---|---|
| `bool` | 0.87% | never |
| `Answer` | none | for 8.4% of tickets |

The model in this test was a stand-in that is always right. A real one adds mistakes of its own.

## Read short texts

```rust
messages
    .into_iter()
    .filter(|text| !is_spam(fingerprint(text)))
    .collect()
```

Text has to become numbers first. This function gives every word one of 512 slots.

```rust
use kintsugi::{EvalCase, neural_fn};

const BUCKETS: usize = 512;
type Fingerprint = [f32; BUCKETS];

/// Marks which words occur. Every word gets one of 512 slots by its hash.
fn fingerprint(text: &str) -> Fingerprint {
    let mut slots = [0.0; BUCKETS];
    for word in text.to_lowercase().split(|c: char| !c.is_alphanumeric()) {
        // Phone numbers and prizes: how long they are says enough.
        let word = match word.contains(|c: char| c.is_ascii_digit()) {
            true => format!("#{}", word.len()),
            false => word.to_owned(),
        };
        let hash = word.bytes().fold(0x811c_9dc5_u32, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
        });
        slots[hash as usize % BUCKETS] = 1.0;
    }
    // Long messages shouldn't count for more than short ones.
    let words = slots.iter().sum::<f32>();
    slots.map(|slot| slot / words.sqrt() * 4.0)
}

#[neural_fn(
    behavior = "Determines whether a text message is spam.",
    eval_suite = [obvious_spam, everyday_messages],
    hidden = 8
)]
fn is_spam(message: Fingerprint) -> bool;
```

You don't need a teacher if people have already made the decisions. The [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) has 5,574 text messages, each marked as spam or not. They go into a `LabelSet`, the network is built from that, and the next build of your program embeds it.

```rust
use compiler::{adapters::*, domain::*, ports::*, services::*};

let file = std::fs::read_to_string(path)?;
let mut messages: Vec<RawSample> = (file.lines())
    .filter_map(|line| line.split_once('\t'))
    .map(|(kind, text)| {
        RawSample::new(fingerprint(text), [f32::from(kind == "spam")])
    })
    .collect();
Rng::seeded(1).shuffle(&mut messages);
let (unseen, known) = messages.split_at(messages.len() / 5);

let mut labels = LabelSet::default();
labels.extend(Dataset::new(known.to_vec()));

let declared = is_spam::unfreeze().task();
let task = Task::new(declared.spec, declared.eval_suite, declared.laws)?;
let builder = Builder {
    trainer: &SimpleMlpTrainer::default(),
    evaluator: &LocalEvalRunner::default(),
    prover: &BoundProver::default(),
    config: BuildConfig::default(),
};
let weights = builder.build(&task, &labels)?;

let provenance = Provenance {
    labels: labels.len(),
    eval_cases: task.suite.cases().len(),
    laws: 0,
};
FsArtifactStore::new().save(&task.spec, &weights, provenance)?;
```

Training takes 40 ms on a 2-core cloud machine and gives 16.5 KB of weights. Over five random splits, 97.6% to 98.0% of the unseen messages were judged correctly. In the first split, 16 of 162 spam messages got through and 10 of 952 normal ones were blocked.

## Learn in staging, freeze in production

```sh
curl localhost:3000/triage -H 'content-type: application/json' \
  -d '{"error_rate": 60, "affected_users": 500,
       "mentions_outage": false, "is_billing": false}'
# true
```

Both use the same handler. Staging is built with the `tune` feature and learns from every request. Production contains the frozen weights and no training code.

```rust
use axum::{Json, Router, routing::post};
use triage::{Ticket, is_urgent};

/// Staging: answers right away and learns from every ticket.
#[cfg(feature = "tune")]
fn decide(ticket: Ticket) -> bool {
    is_urgent::unfreeze().call(ticket).value
}

/// Production: the frozen weights, and nothing else.
#[cfg(not(feature = "tune"))]
fn decide(ticket: Ticket) -> bool {
    is_urgent(ticket)
}

async fn triage(Json(ticket): Json<Ticket>) -> Json<bool> {
    Json(decide(ticket))
}

#[cfg(feature = "tune")]
async fn freeze() -> Result<&'static str, (axum::http::StatusCode, String)> {
    // Training takes a few milliseconds, too long for an async worker.
    let result = tokio::task::spawn_blocking(is_urgent::freeze).await;
    match result.expect("freezing doesn't panic") {
        Ok(()) => Ok("frozen"),
        Err(why) => Err((axum::http::StatusCode::CONFLICT, why.to_string())),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let app = Router::new().route("/triage", post(triage));

    #[cfg(feature = "tune")]
    let app = {
        compiler::install(teacher())?;
        app.route("/freeze", post(freeze))
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:3000").await?;
    Ok(axum::serve(listener, app).await?)
}
```

```sh
cargo run --release --bin serve --features serve,tune   # staging
curl -X POST localhost:3000/freeze                      # once it has seen enough
cargo run --release --bin serve --features serve        # production
```

Freeze too early and you get a `409`. After a single ticket it said `not ready: 1 of 6 eval cases fail`.

`Ticket` also needs `#[derive(serde::Deserialize)]`. Keep `/freeze` away from the public internet, since anyone who reaches it can change the weights.

## Catch stale weights in CI

The same labels always give the same weights, so CI can train again and compare:

```sh
cargo kintsugi check
```

It fails if someone edits a label without freezing again, or adds a law or an eval case that the weights don't satisfy. The labels have to be recorded for this. The [command line](https://kamilrybacki.github.io/kintsugi/md/cli.md) and `CompilationService` do that by default.

## Run it in a browser

```js
urgent(60, 500, false, false); // 1, so it's urgent
```

A frozen function needs no threads, files or clock, so it compiles to WebAssembly without changes. Put it behind a small library:

```toml
[package]
name = "triage-web"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["cdylib"]

[dependencies]
triage = { path = "../example" }

[profile.release]
lto = true
panic = "abort"
strip = true
```

```rust
use triage::{Ticket, is_urgent};

#[unsafe(no_mangle)]
pub extern "C" fn urgent(
    error_rate: f32,
    affected_users: f32,
    mentions_outage: bool,
    is_billing: bool,
) -> bool {
    is_urgent(Ticket {
        error_rate,
        affected_users,
        mentions_outage,
        is_billing,
    })
}
```

```sh
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown
```

```js
const file = await fetch("triage_web.wasm");
const { instance } = await WebAssembly.instantiate(await file.arrayBuffer());
const { urgent } = instance.exports;
```

The file is 1.7 KB, weights included. The [playground](https://kamilrybacki.github.io/kintsugi/#playground) brings the trainer and the prover along and takes 175 KB.
