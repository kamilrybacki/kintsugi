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
use kintsugi::tuning::{Dispatch, FreezeError};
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
| `eval_loss` | Mean loss over the eval suite |
| `pass_rate` | Share of eval cases that pass, 0 to 1 |
| `samples` | Live inputs learned from |
| `dropped` | Live inputs that were never learned from |
| `errors` | Learning steps that failed |

## Freeze while running

After `freeze()`, the plain `is_urgent(ticket)` in the same process uses the frozen weights. Tuning carries on, but the plain function won't change until you freeze again. Next time you start shadow mode, it continues from the frozen weights.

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

This writes live inputs to `.seams/labels/` when you freeze. It's off by default, because real inputs may not belong in your repository.

## Before you point it at production traffic

- Live inputs go to the teacher. If that's a hosted model, check what's in them first.
- Cargo unifies features. If anything in a build enables `kintsugi/online-tuning`, it's on for the whole build. `cargo tree -e features` shows who asked for it.
