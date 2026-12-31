<!-- Generated from docs/source/content.md, see https://kamilrybacki.github.io/nemalite/#reference -->

# Reference

## The attribute

| Argument | Required | Example |
|---|---|---|
| `behavior` | yes | `"Is this ticket urgent?"` |
| `eval_suite` | yes | `[outages, billing]` |
| `always` | no | `[never_for_billing]` |
| `goals` | no | `[few_overlooked, little_trouble]`, see [goals](goals.md) |
| `hidden` | no, default 16 | `32`, or `auto` to let the network [find its size](https://kamilrybacki.github.io/nemalite/md/growing.md) |
| `sealed` | no | no value, [encrypts](https://kamilrybacki.github.io/nemalite/md/sealed.md) weights and labels |

The function takes exactly one argument by value, returns something, has no body and sits at module level.

## Features

| Constructor | Use it for | What the network sees |
|---|---|---|
| `Feature::flag(name)` | yes or no | 0 or 1 |
| `Feature::range(name, min, max)` | numbers with known limits | scaled to -1..1, clamped |
| `Feature::real(name)` | numbers you scale yourself | the value as it is |

`#[derive(Features)]` picks them for you:

| Field or type | Becomes |
|---|---|
| `bool` | a flag |
| any number with `#[range(0.0..=100.0)]` | a range. Values beyond it count as the end |
| any number with `#[unscaled]` | a real |
| an enum without data | one flag per option, named like it in lower case: `is("infrastructure")` |
| a type with features of its own | those features, in place of the field |

Enums also work as outputs, and so do structs with nothing but `bool`s or nothing but `f32`s. For anything else, implement `FeatureEncode` and `FeatureDecode` yourself.

`bool`, `f32` and `[f32; N]` work as inputs without any code. `bool` and `f32` also work as outputs.

## Generated functions

| Function | Returns | Exists |
|---|---|---|
| `f::unfreeze()` | `&'static Tuned<Input, Output>` | with `online-tuning` |
| `f::freeze()` | `Result<(), FreezeError>` | with `online-tuning` |
| `f::decide(input)` | [`Decision<Output>`](feedback.md) | with `feedback` or `online-tuning` |
| `f::explore(input, share)` | the same, sometimes with the other answer | the same, if the function returns `bool` |
| `f::recall(text)` | `Result<Decision<Output>, RecallError>` | with `feedback` or `online-tuning` |
| `f::unlock()` | `Result<(), SealError>` | if the function is [sealed](https://kamilrybacki.github.io/nemalite/md/sealed.md) |

## FreezeError

| Variant | When |
|---|---|
| `NotStarted` | there are no labels yet |
| `NotReady` | eval cases fail, a law can't be proven or a [goal](goals.md) isn't reached |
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
| `nemalite` | `feedback` | `decide` and the log for it, made for production |
| both | `sealed` | [sealed functions](https://kamilrybacki.github.io/nemalite/md/sealed.md) |
| `compiler` | `online-tuning` | `compiler::install` |
| `compiler` | `cli` | `compiler::cli::run`, the [command line](https://kamilrybacki.github.io/nemalite/md/cli.md) |
| `compiler` | `openai` | `OpenAiTeacher` |

## Files

| Path | Contents |
|---|---|
| `.nemalite/artifacts/<hash>.bin` | weights: a 48-byte header plus 4 bytes per parameter |
| `.nemalite/labels/<hash>.csv` | labels, if you record them. The columns `by` and `weight` appear once there is [feedback](feedback.md), and `from` once a label [says where it's from](goals.md#labels-that-belong-together) |
| `.nemalite/*/<hash>.sealed` | the same two for a [sealed](https://kamilrybacki.github.io/nemalite/md/sealed.md) function, encrypted |
| `.nemalite/proofs/<hash>.lean` | [Lean proofs](https://kamilrybacki.github.io/nemalite/md/lean.md), if you save them |
| `.nemalite/decisions/` | what a [learning program](self-learning.md) was told, ignored by Git |
| `nemalite.lock` | which weights each function uses, and what became of its goals |
| `.nemalite/live/<hash>.csv` | scores for `watch`, ignored by Git |

Commit all of them but those that Git ignores. They live next to the `Cargo.toml` of the crate that declares the function.
