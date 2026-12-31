# Shadow mode

In shadow mode a function answers real inputs and learns from them at the same time.

## Start it

Install a teacher once at startup. The first `call` starts a worker thread for that function.

```rust
compiler::install(teacher)?;
```

> The first call panics if no teacher is installed. Otherwise you'd be staring at a network that never improves and wondering why.

## Read the answer

```rust
use nemalite::tuning::{Dispatch, FreezeError};
use triage::is_urgent;

let ticket = triage::outages()[0].input;
let answer = is_urgent::unfreeze().call(ticket);
if answer.dispatch == Dispatch::QueueFull {
    println!(
        "teacher is falling behind, {} dropped",
        answer.stats.dropped
    );
}
if let Some(error) = is_urgent::unfreeze().last_error() {
    eprintln!("last failed step: {error}");
}

match is_urgent::freeze() {
    Ok(()) => println!("frozen"),
    Err(error @ FreezeError::NotReady { .. }) => println!("{error}"),
    Err(other) => return Err(other.into()),
}
```

`answer.value` is the prediction. `answer.stats` describes the exact network that made it:

| Field | Meaning |
|---|---|
| `agreement` | Share of the last 500 live inputs it answered like the teacher, before learning from them |
| `eval_loss` | Mean loss over the eval suite |
| `pass_rate` | Share of eval cases that pass, 0 to 1 |
| `samples` | Live inputs learned from |
| `dropped` | Live inputs that were never learned from |
| `errors` | Learning steps that failed |
| `shape` | Layer widths. They only change with [`hidden = auto`](growing.md) |

Look at `agreement` and `eval_loss` together. The eval suite never changes, so its loss can't tell you that your traffic has. Agreement can, but it only knows what came in lately.

## Freeze while running

After `freeze()`, the plain `is_urgent(ticket)` in the same process uses the frozen weights. Tuning carries on, but the plain function won't change until you freeze again. Next time you start shadow mode, it continues from the frozen weights.

## Let it freeze by itself

```rust
use compiler::services::OnlineTuningConfig;

compiler::install_with(
    teacher,
    OnlineTuningConfig {
        freeze_every: Some(1_000),
        record_progress: true,
        ..OnlineTuningConfig::default()
    },
)?;
```

After every 1,000 new labels it trains fresh weights and sets aside up to 500 of the newest labels as a test. The new weights go in if they pass every eval case, keep every law and get more of that test right than the weights in use. Otherwise the old ones stay.

If your program finds out later how a decision went, it can [say so](feedback.md), and needs no teacher for that.

This happens on the function's worker thread. Your calls don't wait, but learning does, and new inputs queue up meanwhile.

Weights are still written next to your `Cargo.toml`, so use this where the source code is. A program that restarts there picks up the last frozen weights without a rebuild.

## Watch it learn

`record_progress` makes the program write its scores, but no inputs, to `.nemalite/live/`. Git ignores that folder. With the [command line](cli.md) set up, this draws them live in a second terminal:

```sh
cargo nemalite watch
```

This is [`examples/live_learning.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/live_learning.rs) at the end of a run. It gets 5,000 tickets of all kinds and then 10,000 that are borderline:

```text
is_urgent: 14965 live inputs, 85.7% of eval cases pass

  agreement with the teacher, last 500: 99.0%
    100%   ▄▆▆▆▆▆████▆▅▇█▇▆▆▇▁ ▅▄▂▂▅▃▄▆▃▄▆▆▅▆███▆▅▄▅▅▅▆▆▇▆▆▆▃▇▇▅▅▆▅▆▄
          ▅██████████████████████████████████████████████████████████
         ▂███████████████████████████████████████████████████████████
         ████████████████████████████████████████████████████████████
     90% ████████████████████████████████████████████████████████████

  eval loss: 18.9896
   18.99                                                      ▃▄▅▅▆▇█
                                                       ▁▄▅▆▇▇▇███████
                                                      ▅██████████████
                                                  ▂▅▆████████████████
       0                                      ▃▅▆████████████████████
         0                                                      14965

  after 11000: kept the frozen weights: 99.2% right on the newest 500, new ones 98.8%
  after 12000: froze new weights: 100.0% right on the newest 500, before 99.4%
  after 13000: kept the frozen weights: 99.8% right on the newest 500, new ones 98.4%
  after 14000: kept the frozen weights: 99.6% right on the newest 500, new ones 99.4%
```

Around ticket 9,000 the learning network starts to forget the ordinary tickets, because it only practises on the latest 4,096. Agreement stays at 99% since no ordinary tickets come in, but the loss shoots up. The frozen weights are fine: they're trained on all remembered labels and have to pass every eval case.

## Limit the memory

`label_capacity` sets how many live labels a function remembers, 20,000 by default. The oldest go first. Labels from `.nemalite/labels/` always stay. `replay_capacity` is the number the learning network practises on.

If your teacher changes its mind, old labels hold new weights back until they're forgotten. A lower `label_capacity` gets you there sooner.

## Record the labels

```rust
use compiler::services::OnlineTuningConfig;

compiler::install_with(
    teacher,
    OnlineTuningConfig {
        record_labels: true,
        ..OnlineTuningConfig::default()
    },
)?;
```

This writes live inputs to `.nemalite/labels/` when you freeze. It's off by default, because real inputs may not belong in your repository.

## Before you point it at production traffic

- Live inputs go to the teacher. If that's a hosted model, check what's in them first.
- Cargo unifies features. If anything in a build enables `nemalite/online-tuning`, it's on for the whole build. `cargo tree -e features` shows who asked for it.
