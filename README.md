# Kintsugi

Named after the craft of mending broken pottery with gold. Where a network cracks on its eval cases,
a teacher fills the gap with gold labels. What remains are the golden seams: the finished weights in
`.seams/`.

**[Documentation](https://kamilrybacki.github.io/kintsugi/)** with a quickstart, more examples and a
[playground](https://kamilrybacki.github.io/kintsugi/#playground) that trains and proves in your browser.

A proof of concept: describe a function in natural language, back it with an eval suite, and get a
micro neural network that runs locally in nanoseconds.

```rust
#[neural_fn(
    behavior = "Determines whether a support ticket is an urgent infrastructure outage.",
    eval_suite = [test_outages, test_billing],
    always = [never_for_billing]
)]
fn is_urgent(input: TicketFeatures) -> bool;

fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}
```

Weights only ship if every eval case passes and every law is **proven** for all possible inputs.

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

## From the command line

`cargo kintsugi` does everything between the declaration and the commit, see
[how to set it up](https://kamilrybacki.github.io/kintsugi/#cli):

```sh
cargo kintsugi sample is_urgent > sample.csv   # inputs that need an answer
cargo kintsugi label is_urgent sample.csv
cargo kintsugi freeze is_urgent                # train, prove, store
cargo kintsugi check                           # for CI: do labels, cases, laws and weights fit?
```

## For coding agents

There are skills to add, find and review neural functions. In Claude Code:

```text
/plugin install kintsugi --marketplace kamilrybacki/kintsugi
```

Elsewhere: `npx skills add kamilrybacki/kintsugi`. The documentation is available
[as Markdown](https://kamilrybacki.github.io/kintsugi/llms.txt), and [AGENTS.md](AGENTS.md) is about working
on Kintsugi itself.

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

## Lean as a second opinion

Kintsugi proves laws itself. `LeanProver` writes the network and its laws down as a single
[Lean](https://lean-lang.org) file, together with a checker that is proven correct in Lean, and has Lean's
kernel prove every law again:

```rust
let proof = LeanProver::export(&task, &weights)?;
LeanProver::default().check(&proof)?;
FsArtifactStore::new().save_proof(&task.spec, &proof)?; // .seams/proofs/<spec hash>.lean
```

It can also replace `BoundProver`, and then nothing is frozen unless Lean agrees. The theorem allows for
rounding: it holds even if every neuron is off by the tolerance stated in the file. That the 32-bit code
stays within this tolerance is calculated and tested in Rust, not proven in Lean.

## Tests

The tests need two runs, because shadow mode does not exist without its feature:

```sh
cargo test --workspace
cargo test --workspace --all-features
```

The one that runs Lean needs it on the `PATH`: `cargo test -p compiler -- --ignored lean`.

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
- **`freeze()` can refuse.** It trains from all labels collected so far. If an eval case fails or a
  law cannot be proven, it returns an error and stores nothing.
- **Same labels, same bytes.** Weights are a pure function of their labels. The order in which they
  arrived does not matter, nor does the platform; CI checks Linux, macOS,
  Windows and WebAssembly.
- **Labels can be recorded** in `.seams/labels/`, one CSV line per input. Correct a line and compile
  again to fix a mistake of the teacher. Ahead-of-time compilation records them by default. Shadow
  mode only does so if you ask for it, because live inputs may not belong into a repository.
- **Laws cover flags and bounded numbers.** They are for functions that return flags. Proofs take
  microseconds for small inputs but get harder with every feature.
- **`call()` does not wait for the teacher.** If the worker cannot keep up, inputs are dropped and
  counted in `TrainingStats::dropped`.
- **Changing the cases of an eval suite does not invalidate weights**, because a macro only sees the
  suite's name. The same goes for laws. Assert the cases against the frozen function in a unit test.
- **A passed eval suite says little if the suite is small.** Laws and cases close to your thresholds
  help.
- **Cargo unifies features.** If anything in the same build enables `kintsugi/online-tuning`, it is
  on for everyone. Build production binaries on their own and check `cargo tree -e features`.

## Not included

- Text inputs. Features are numbers and flags, so text has to be turned into numbers first. The
  [documentation](https://kamilrybacki.github.io/kintsugi/#advanced-read-short-texts) does that for short
  messages.

## License

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your
option. Unless you state otherwise, contributions you submit are licensed the same way.
