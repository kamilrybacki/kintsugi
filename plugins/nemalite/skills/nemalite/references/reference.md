<!-- Generated from docs/source/content.md, see https://kamilrybacki.github.io/nemalite/#reference -->

# Reference

## The attribute

| Argument | Required | Example |
|---|---|---|
| `behavior` | yes | `"Is this ticket urgent?"` |
| `eval_suite` | yes | `[outages, billing]` |
| `always` | no | `[never_for_billing]` |
| `hidden` | no, default 16 | `32`, or `auto` to let the network [find its size](https://kamilrybacki.github.io/nemalite/md/growing.md) |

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
| `nemalite` | `online-tuning` | `unfreeze` and `freeze` |
| `compiler` | `online-tuning` | `compiler::install` |
| `compiler` | `cli` | `compiler::cli::run`, the [command line](https://kamilrybacki.github.io/nemalite/md/cli.md) |
| `compiler` | `openai` | `OpenAiTeacher` |

## Files

| Path | Contents |
|---|---|
| `.seams/artifacts/<hash>.bin` | weights: a 48-byte header plus 4 bytes per parameter |
| `.seams/labels/<hash>.csv` | labels, if you record them |
| `.seams/proofs/<hash>.lean` | [Lean proofs](https://kamilrybacki.github.io/nemalite/md/lean.md), if you save them |
| `nemalite.lock` | which weights each function uses |
| `.seams/live/<hash>.csv` | scores for `watch`, ignored by Git |

Commit all of them but the last. They live next to the `Cargo.toml` of the crate that declares the function.
