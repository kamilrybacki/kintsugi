<!-- page: quickstart | Quickstart -->

# Quickstart

By the end of this page you have a function that was tuned offline and a build that contains no tuning code. It takes one library, two small binaries and a build script.

> Kintsugi is a proof of concept and isn't on crates.io. Depend on the repository instead.

## Add the dependencies

`kintsugi` goes into every build. `compiler` does the training and only comes along with the `tune` feature.

```toml
# Cargo.toml
{{Cargo.toml#head}}
```

Cargo won't notice on its own when the first weights show up. This build script fixes that:

```rust
// build.rs
{{build.rs}}
```

## Describe the input

The teacher sees these names and ranges, so pick names a colleague would understand. Write the values as they are, in percent or users. The library does the scaling.

```rust
// src/lib.rs
{{src/lib.rs#input}}
```

## Declare the function

```rust
{{src/lib.rs#declaration}}
```

A language model only knows what the description says. If your eval cases expect 40%, write 40%.

## Write a law

A law has to hold for every ticket there could ever be, including the ones your tests don't cover. Kintsugi proves it before it lets you ship.

```rust
{{src/lib.rs#law}}
```

## Write the eval suites

An eval suite is a normal function that returns cases. They're only used to score the network, never to train it. All of them have to pass.

```rust
{{src/lib.rs#suites}}
```

## Tune and freeze

`MockTeacher` answers from a rule you write yourself, so this runs offline and takes a few seconds. Once it works, swap in a [language model](#teachers).

```rust
// src/bin/tune.rs
{{src/bin/tune.rs}}
```

```sh
cargo run --release --bin tune --features tune
# learned from 175 tickets
```

You now have a weight file in `.seams/artifacts/` and an entry in `kintsugi.lock`. Commit both.

## Use it

```rust
// src/main.rs
{{src/main.rs}}
```

```sh
cargo run --release
# Wake someone up.
```

There's no teacher and no training code in this build. Try calling `is_urgent::unfreeze()` here: it won't compile.

## Add a test

If you add cases to a suite later, nothing forces you to retrain. This unit test will:

```rust
{{src/lib.rs#test}}
```

<!-- page: how-it-works | How it works -->

# How it works

`#[neural_fn]` generates two versions of your function. A Cargo feature decides which ones you get.

| | Frozen | Shadow mode |
|---|---|---|
| Feature | default | `online-tuning` |
| Call | `is_urgent(ticket)` | `is_urgent::unfreeze().call(ticket)` |
| Returns | `bool` | `bool`, scores, dispatch status |
| Weights | embedded at compile time | swapped while the program runs |

## Learning

1. `call` answers from the current network and puts the input into a queue.
2. A worker thread takes up to 32 inputs and asks the teacher to label them.
3. The trainer runs eight small batches, picked at random from the last 4,096 labelled inputs.
4. The new weights are scored on the eval suite and swapped in without a lock.

If the teacher can't keep up, the queue fills and new inputs are dropped, but callers don't wait. With a teacher that took 200 ms per request, the median of 20,000 calls was 0.8 µs and the slowest took 41 µs.

## Freezing

The network you've been talking to is not the one that ships. It depends on timing: which inputs ended up in the same batch, and when.

`freeze()` starts over. It sorts all labels, trains a new network from them, and checks it:

1. Every law is proven. If the proof finds an input that breaks one, that input becomes training data and training starts again.
2. Every eval case passes.
3. The weights go to `.seams/artifacts/`.

If that doesn't work out after three fresh starts, `freeze()` returns an error and writes nothing. With 200 labels it usually takes about 6 ms.

## Same labels, same bytes

Weights are a pure function of their labels. The order in which the labels arrived doesn't matter. Neither does the machine: training avoids the system's math library, because those disagree in the last digits. CI trains the same network on Linux, macOS and Windows and compares the bytes.

## Labels you can read

Labels can be kept in `.seams/labels/`, one line per input:

```text
error_rate,affected_users,mentions_outage,is_billing,=value
62.5,340,0,0,1
5,9000,1,1,0
```

If the teacher got one wrong, fix the line and compile again. You get a diff in the pull request, and the teacher isn't asked a second time.

[Compiling ahead of time](#examples) records labels by default, because its inputs are made up. Shadow mode only does it when you [ask for it](#shadow-mode).

## What breaks the build

The compiler checks frozen weights. Your build fails if:

- there are no weights for this declaration
- the weight file is damaged
- the weights belong to an older version of the declaration
- an input or output feature was renamed, reordered or rescaled

The declaration is hashed: name, types, description, names of the eval suites and laws, and network size. Change any of them and you need new weights. You can move the function to another module without retraining.

## The network

It has two layers: one hidden layer with ReLU, and an output that is a sigmoid for flags or left as it is for numbers. The hidden layer has 16 neurons unless you ask for something else. The forward pass is plain Rust without `unsafe`, and it doesn't allocate in a frozen build.

<!-- page: laws | Laws -->

# Laws

Eval cases check the inputs you thought of. A law covers all of them.

```rust
use kintsugi::law::{Law, at_least, is, is_not};

fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}

fn always_when_everything_fails() -> Law<bool> {
    Law::when(at_least("error_rate", 80.0))
        .and(is_not("is_billing"))
        .returns(true)
}
```

List them under `always` in the declaration.

## Why eval cases aren't enough

For this page, 200 networks were trained on 200 labelled tickets each. 191 of them passed every eval case. 19 of those 191 still called some billing ticket urgent.

With the law in place, 196 of the 200 could be frozen, each with a proof. The other four were refused.

## How a proof works

The network is small enough to reason about as a whole. Kintsugi computes the highest score it could give to any billing ticket. If that's still below the threshold, the law holds. If it can't tell, it cuts the range of inputs in half and looks at both parts again.

The calculation includes the rounding errors of the code that ships. The slowest proof in the experiment above took 0.05 ms.

## Conditions

| Condition | Holds when |
|---|---|
| `is("flag")` | the flag is set |
| `is_not("flag")` | the flag isn't set |
| `at_least("number", x)` | the value is `x` or more |
| `at_most("number", x)` | the value is `x` or less |

Chain them with `.and(..)`. Numbers are in natural units, the way you declared them.

## When teacher and law disagree

The law wins. If a teacher calls a billing ticket urgent, the label is corrected before training. An eval case that contradicts a law is an error, because one of the two must be a mistake.

## What laws can't do

- They only work for functions that return flags: `bool`, or an enum with one flag per option.
- A `Feature::real` has no declared range, so a law has to give both `at_least` and `at_most` for it.
- Proofs get harder with every feature. If one can't be finished, `freeze()` tells you which law it was.

<!-- page: shadow-mode | Shadow mode -->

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
{{src/bin/llm.rs#shadow}}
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
{{src/bin/llm.rs#record}}
```

This writes live inputs to `.seams/labels/` when you freeze. It's off by default, because real inputs may not belong in your repository.

## Before you point it at production traffic

- Live inputs go to the teacher. If that's a hosted model, check what's in them first.
- Cargo unifies features. If anything in a build enables `kintsugi/online-tuning`, it's on for the whole build. `cargo tree -e features` shows who asked for it.

<!-- page: teachers | Teachers -->

# Teachers

The teacher supplies the right answers. Two come with Kintsugi, and you can write your own.

## A language model

`OpenAiTeacher` talks to any server that offers `/v1/chat/completions`: OpenAI, Ollama, llama.cpp, vLLM, LM Studio, OpenRouter, LiteLLM.

```sh
export OPENAI_BASE_URL=http://localhost:11434/v1   # leave out for OpenAI itself
export OPENAI_API_KEY=...                          # if the server wants one
export OPENAI_MODEL=qwen3:8b
```

```rust
compiler::install(OpenAiTeacher::new(OpenAiConfig::from_env()?))?;
```

The model only labels. Inputs are drawn locally, evenly across the ranges you declared, and sent 25 at a time. Labelling 500 inputs takes 20 requests and about 27,000 input tokens for a function with four features.

> The adapter has been run against a real llama.cpp server. Nobody has measured yet how good the labels of any particular model are, so look at the cases it gets wrong before you trust the result.

### Settings

```rust
{{src/bin/llm.rs#llm}}
```

Nothing like `temperature` is sent unless you add it, because some models reject it.

Rate limits, server errors and malformed replies are retried, and `Retry-After` is respected. A wrong key or an empty account is reported right away.

## A rule you write

`MockTeacher` answers from a closure. Use it in tests, or to try things out as in the [quickstart](#quickstart).

## Your own

Anything that knows the answer can teach: a slow rule engine, an old service, a table of decisions people made. Implement `TeacherProvider`:

```rust
{{src/bin/custom_teacher.rs#custom_teacher}}
```

`InputSampler` draws the inputs, so you only add the label. If a teacher returns something that doesn't fit the declared features, it's rejected before training.

<!-- page: examples | Examples -->

# Examples

All of these compile and run against the current version.

## Return a number

Outputs can have a range too. This function returns seconds.

```rust
{{src/bin/retry.rs#retry}}
```

A number counts as correct if it's off by at most 2.5% of the range, which is 1.5 seconds here. You can change that with `LocalEvalRunner::tolerance`.

## Pick one of several

One flag per option, and the highest wins. Laws work here as well.

```rust
{{src/bin/route.rs#route}}
```

## Compile ahead of time

No traffic to learn from yet? `CompilationService` does it all in one go: it gets labels from the teacher, trains, proves and scores. If cases fail, it asks for more labels close to them and starts over, five rounds at most.

The service is async. This example waits for it with a small crate: `cargo add pollster`.

```rust
{{src/bin/ahead.rs}}
```

The labels end up in `.seams/labels/`. Run it again and it uses those instead of asking the teacher.

## More in the repository

- [shadow_tuning.rs](https://github.com/kamilrybacki/kintsugi/blob/main/examples/shadow_tuning.rs): the full cycle with progress output
- [production.rs](https://github.com/kamilrybacki/kintsugi/blob/main/examples/production.rs): the frozen build, with timing
- [llm_teacher.rs](https://github.com/kamilrybacki/kintsugi/blob/main/examples/llm_teacher.rs): a language model as teacher, listing the cases it disagrees on

<!-- page: reference | Reference -->

# Reference

## The attribute

| Argument | Required | Example |
|---|---|---|
| `behavior` | yes | `"Is this ticket urgent?"` |
| `eval_suite` | yes | `[outages, billing]` |
| `always` | no | `[never_for_billing]` |
| `hidden` | no, default 16 | `32` |

The function takes exactly one argument by value, returns something, has no body and sits at module level.

## Features

| Constructor | Use it for | What the network sees |
|---|---|---|
| `Feature::flag(name)` | yes or no | 0 or 1 |
| `Feature::range(name, min, max)` | numbers with known limits | scaled to -1..1, clamped |
| `Feature::real(name)` | numbers you scale yourself | the value as it is |

`bool`, `f32` and `[f32; N]` work as inputs without any code. `bool` and `f32` also work as outputs.

## Generated functions

These exist only with `online-tuning`.

| Function | Returns |
|---|---|
| `f::unfreeze()` | `&'static Tuned<Input, Output>` |
| `f::freeze()` | `Result<(), FreezeError>` |

## FreezeError

| Variant | When |
|---|---|
| `NotStarted` | there are no labels yet |
| `NotReady` | eval cases fail or a law can't be proven |
| `Failed` | something else went wrong, such as writing the file |

## Dispatch

| Variant | What happened to the input |
|---|---|
| `Queued` | it will be learned from |
| `QueueFull` | the worker is behind, so it was dropped |
| `WorkerGone` | the worker thread has died and nothing is learned anymore |

## Cargo features

| Crate | Feature | Adds |
|---|---|---|
| `kintsugi` | `online-tuning` | `unfreeze` and `freeze` |
| `compiler` | `online-tuning` | `compiler::install` |
| `compiler` | `openai` | `OpenAiTeacher` |

## Files

| Path | Contents |
|---|---|
| `.seams/artifacts/<hash>.bin` | weights: a 48-byte header plus 4 bytes per parameter |
| `.seams/labels/<hash>.csv` | labels, if you record them |
| `kintsugi.lock` | which weights each function uses |

Commit all of them. They live next to the `Cargo.toml` of the crate that declares the function.

<!-- page: limits | Limits -->

# Limits

Kintsugi is a proof of concept. You're most likely to run into these.

**No text inputs.** Features are numbers and flags. Text needs an embedding or feature hashing first.

**Editing a suite or a law doesn't invalidate weights.** Kintsugi only tracks their names. Add the unit test from the [quickstart](#quickstart) and you'll notice.

**A small suite is easy to pass.** The network on the start page passes all six cases after 40 tickets and still gets 5% of random ones wrong. Add cases close to your thresholds, where it's most likely to slip.

**Label quality is unmeasured.** Language models make mistakes, and nobody has benchmarked them for this yet.

**Declarations need module level.** `#[neural_fn]` doesn't work inside another function.

**It's not on crates.io.** The `kintsugi` crate there is an unrelated project, so use the Git dependency.

## License

MIT or Apache-2.0, your choice.
