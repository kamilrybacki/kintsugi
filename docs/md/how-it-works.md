# How it works

`#[nematic_fn]` generates two versions of your function. A Cargo feature decides which ones you get.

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

Weights are a pure function of their labels. The order in which the labels arrived doesn't matter. Neither does the machine: training avoids the system's math library, because those disagree in the last digits. CI trains the same network on Linux, macOS and Windows and compares the bytes. The WebAssembly build behind the [playground](https://kamilrybacki.github.io/nemalite/#playground) gets the same check.

The numbers you put in are up to you. If your `FeatureEncode` calls `log10`, `sin` or anything like it, round the result, because its last digit can differ between machines too. The code from the playground does that.

## Labels you can read

Labels can be kept in `.seams/labels/`, one line per input:

```text
error_rate,affected_users,mentions_outage,is_billing,=value
62.5,340,0,0,1
5,9000,1,1,0
```

If the teacher got one wrong, fix the line and compile again. You get a diff in the pull request, and the teacher isn't asked a second time.

[Compiling ahead of time](examples.md) records labels by default, because its inputs are made up. Shadow mode only does it when you [ask for it](shadow-mode.md).

## What breaks the build

The compiler checks frozen weights. Your build fails if:

- there are no weights for this declaration
- the weight file is damaged
- the weights belong to an older version of the declaration
- an input or output feature was renamed, reordered or rescaled

The declaration is hashed: name, types, description, names of the eval suites, laws and goals, and network size. Change any of them and you need new weights. You can move the function to another module without retraining.

## The network

It has two layers: one hidden layer with ReLU, and an output that is a sigmoid for flags or left as it is for numbers. The hidden layer has 16 neurons unless you ask for something else. You can also let the network [find its own size](growing.md), and then it may have up to three hidden layers. The forward pass is plain Rust without `unsafe`, and it doesn't allocate in a frozen build.
