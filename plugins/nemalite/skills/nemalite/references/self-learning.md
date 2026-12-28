<!-- Generated from docs/source/content.md, see https://kamilrybacki.github.io/nemalite/#self-learning -->

# A program that learns

You don't need labels, a teacher or a build with weights to begin with. A function can start out knowing nothing but its laws, and learn while it works.

## 1. Declare what goes in and what comes out

```rust
use nemalite::law::{Law, is};
use nemalite::{EvalCase, Features, nematic_fn};

#[derive(Clone, Copy, Debug, Features)]
struct Job {
    #[range(0.0..=500.0)]
    megabytes: f32,
    #[range(0..=10)]
    attempts: u8,
    network: Network,
    is_payment: bool,
}

#[derive(Clone, Copy, Debug, Features)]
enum Network {
    Good,
    Slow,
    Down,
}

/// What to do with a job that has failed.
#[derive(Clone, Copy, Debug, Features, PartialEq)]
enum Next {
    Retry,
    Wait,
    GiveUp,
}

#[nematic_fn(
    behavior = "What to do with a job that has failed.",
    eval_suite = [obvious],
    always = [payments_are_never_repeated]
)]
fn next(job: Job) -> Next;

fn payments_are_never_repeated() -> Law<Next> {
    Law::when(is("is_payment")).returns(Next::GiveUp)
}
```

`#[derive(Features)]` makes both types readable for a network. A number needs its range. An enum is one option out of several.

## 2. Say where it may remember things

```rust
compiler::learn_in(&folder)?;
```

That's all the setup there is. The program needs `nemalite` and `compiler`, both with the feature `online-tuning`. No `build.rs`, no other binary, no source code next to it.

## 3. Decide, and say what would have been right

```rust
let decision = next::decide(job);
let right = decision.answer == best;
decision.should_have_been(best);
```

If you only know what an answer has cost, or if somebody says it hours later, there's [a way for that](feedback.md), too.

## What becomes of it

This is [`examples/self_learning.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/self_learning.rs), started twice. Nobody has written down what works. It only shows in what it's told:

```text
Run 1
decisions  wrong in the last 200
      200                   6.5%
      400                   4.0%
      600                   0.0%
      800                   0.0%
     1000                   0.5%

Run 2
decisions  wrong in the last 200
      200                   0.0%
```

The network it ends up with has 700 bytes. A payment was never repeated in between, not even at the start: until there are weights with a proof, the law answers in place of the network.

## What happens in the background

1. Each decision that was told how it went is written to the folder, and becomes a label.
2. After the first ten, and then whenever there are a tenth more, a new network is trained on another thread. Your program doesn't wait for it.
3. The new network takes over if it passes every eval case, if every law is proven for it, and if it does better on the newest decisions, or as well after hearing of more.
4. After a restart, everything goes on from the folder. If the program is killed, it only loses what it was told in the last moment and hadn't written yet.

It remembers the last 20,000 decisions. `compiler::install_in` lets you change that and everything else, and add a [teacher](https://kamilrybacki.github.io/nemalite/md/teachers.md).

## How light it is

| | |
|---|---|
| Libraries it brings along | 9 |
| Added to the size of the program | 0.8 MB |
| All of the learning above, 1,000 decisions | about 1.5 seconds of one CPU core |
| A clean build of the libraries, on two cores | 10.5 seconds |

## Before you ship it

- **Laws first.** Whoever tells it how a decision went can change what it does. Laws hold anyway, so state everything that must never happen.
- **At first it guesses.** Until the first network has passed the eval cases, answers come from one that has just begun. If that's too risky, start with [labels](https://kamilrybacki.github.io/nemalite/md/cli.md) or keep your old code next to it.
- **The folder contains live inputs.** Treat it like a log. For a [sealed](https://kamilrybacki.github.io/nemalite/md/sealed.md) function it's encrypted.
- **One program per folder.** Two that write to the same one don't hear of each other.
- **Another declaration starts anew.** What it knows belongs to the exact description, types, eval suites and laws. To take old decisions along, use `cargo nemalite learn`.
- **Nobody can review it.** Weights that learn in production aren't in your repository. If that matters, let production only [keep a log](feedback.md#in-production), and train where the source code is.
