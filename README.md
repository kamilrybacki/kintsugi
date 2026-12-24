# Kintsugi

Named after the craft of mending broken pottery with gold. Where a network cracks on its eval cases,
a teacher fills the gap with gold labels. What remains are the golden seams: the finished weights in
`.seams/`.

A proof of concept: describe a function in natural language, back it with an eval suite, and get a
micro neural network that runs locally in nanoseconds.

```rust
#[neural_fn(
    behavior = "Determines whether a support ticket is an urgent infrastructure outage.",
    acceptance = "Pass rate >= 0.98, latency < 100us",
    eval_suite = [test_outages, test_billing]
)]
fn is_urgent(input: TicketFeatures) -> bool;
```

| Build                    | What exists                                                              |
|--------------------------|--------------------------------------------------------------------------|
| default                  | `is_urgent(x) -> bool`, weights embedded at compile time                 |
| feature `online-tuning`  | additionally `is_urgent::unfreeze().call(x)` and `is_urgent::freeze()`   |

## Try it

```sh
# Learn from live traffic, then freeze to .seams/ and kintsugi.lock
cargo run --release --example shadow_tuning --features online-tuning

# The same function without any tuning code
cargo run --release --example production --features frozen

# Start over
rm -r .seams kintsugi.lock
```

## A language model as teacher

`OpenAiTeacher` (feature `openai` of `compiler`) works with every server that offers
`/v1/chat/completions`: OpenAI, Ollama, llama.cpp, vLLM, LM Studio, OpenRouter, LiteLLM, ...

```sh
export OPENAI_BASE_URL=http://localhost:11434/v1   # Ollama; leave out for OpenAI itself
export OPENAI_API_KEY=...                          # if the server wants one
export OPENAI_MODEL=qwen3:8b
cargo run --release --example llm_teacher --features openai
```

For shadow mode, install it at startup:

```rust
compiler::install(OpenAiTeacher::new(OpenAiConfig::from_env()?))?;
```

- **The description is all the model knows.** If the eval suite expects a threshold, the `behavior`
  text has to state it.
- **The model only labels.** Inputs are drawn locally from the declared feature ranges. One request
  labels `batch_size` inputs (25 by default), so `initial_samples: 500` means 20 requests.
- **If the server rejects `response_format`,** set `reply_format` to `JsonObject` or `Text`.
- **Model-specific parameters** such as `temperature` or `reasoning_effort` go into `extra_body`.
  None are sent by default, because some models reject them.
- **In shadow mode, live inputs are sent to the server.** Mind what is in them.

## Tests

The tests need two runs, because shadow mode does not exist without its feature:

```sh
cargo test --workspace
cargo test --workspace --all-features
```

## Layout

- `lib/` (crate `kintsugi`) is what applications depend on. By default it has no runtime dependencies.
- `macros/` holds `#[neural_fn]`, re-exported by `kintsugi`.
- `compiler/` trains. It is a development tool and does not belong into production builds.

`kintsugi` does not know the compiler. Shadow mode talks to the `TuningBackend` trait, and
`compiler::install(teacher)` plugs in the implementation at startup.

## Using it in a crate

1. Implement `FeatureEncode` for the input. Feature names and ranges are what a teacher sees.
2. Write eval suites as `fn() -> Vec<EvalCase<Input, Output>>`.
3. Add this `build.rs`, so that Cargo notices the first frozen weights:
   ```rust
   fn main() {
       println!("cargo::rerun-if-changed=.seams");
   }
   ```
4. Run with `online-tuning` and an installed teacher, or compile ahead of time with
   `CompilationService` as in `compiler/tests/compile_declared_function.rs`.
5. Commit `.seams/` and `kintsugi.lock`.

## Behavior worth knowing

- **Broken weights do not compile.** Missing, corrupt or outdated weights are compile errors in a
  default build. Renaming, reordering or rescaling a feature counts as outdated.
- **`freeze()` can refuse.** It returns an error while the acceptance criteria are not met.
- **`call()` does not wait for the teacher.** If the worker cannot keep up, inputs are dropped and
  counted in `TrainingStats::dropped`.
- **Changing the cases of an eval suite does not invalidate weights**, because a macro only sees the
  suite's name. Assert the cases against the frozen function in a unit test to catch that.
- **A passed eval suite says little if the suite is small.** In the example, the network passes all
  14 cases after about 60 tickets, but agrees with the teacher on only 97% of random tickets.
- **Cargo unifies features.** If anything in the same build enables `kintsugi/online-tuning`, it is on
  for everyone. Build production binaries on their own and check `cargo tree -e features`.

## Not included

- Text inputs. Features are numbers and flags, so text needs an embedding or feature hashing first.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your
option. Unless you state otherwise, contributions you submit are licensed the same way.
