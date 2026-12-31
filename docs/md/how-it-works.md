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

If the teacher can't keep up, the queue fills and new inputs are dropped, but callers don't wait. With a teacher that took 200 ms per request, the median of 20,000 calls was 0.13 µs and the slowest took 46 µs.

## Freezing

The network you've been talking to is not the one that ships. It depends on timing: which inputs ended up in the same batch, and when.

`freeze()` starts over. It sorts all labels, trains a new network from them, and checks it:

1. Every law is proven. If the proof finds an input that breaks one, that input becomes training data and training starts again.
2. Every eval case passes.
3. The weights go to `.nemalite/artifacts/`.

If that doesn't work out after three fresh starts, `freeze()` returns an error and writes nothing. With 200 labels it usually takes about 3 ms.

## When the labels are facts

Some labels say how things should be, and others say what really happened: labels by people, [feedback](feedback.md), and what a metric has measured. Facts are few and never tidy. A small network that learns them on its own picks up some of the noise, and a different part of it with every start. So from 40 facts on, it gets masters:

1. Three kinds of boosted trees, three kinds of networks and a straight line learn from the facts. Some are careful, and others learn everything by heart. There are eight of each. Every one of them leaves out an eighth of the facts, and is only asked about those.
2. They form a council. Whoever is right about facts it hasn't seen gets more of a say.
3. Nemalite makes up 10,000 inputs or more, each from a fact and one that is like it, and asks the council about them.
4. The network that ships learns from all of that. There is plenty of it now, and most of the noise is gone.

The masters never ship. Together they would be thousands of times too big, and most of what they know [fits into a small network](https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf). [Compared with others](compared.md) shows what that is worth.

It takes seconds and not milliseconds: about 10 for 3,000 facts with 10 inputs, on one core. A program that learns [while it runs](self-learning.md) doesn't have that time, so there it works without masters. `cargo nemalite freeze` asks them.

## Same labels, same bytes

Weights are a pure function of their labels. The order in which the labels arrived doesn't matter. Neither does the machine: training avoids the system's math library, because those disagree in the last digits. CI trains the same network on Linux, macOS and Windows and compares the bytes. The WebAssembly build behind the [playground](https://kamilrybacki.github.io/nemalite/#playground) gets the same check.

The numbers you put in are up to you. If your `FeatureEncode` calls `log10`, `sin` or anything like it, round the result, because its last digit can differ between machines too. The code from the playground does that.

## Labels you can read

Labels can be kept in `.nemalite/labels/`, one line for each:

```text
error_rate,affected_users,mentions_outage,is_billing,=value
62.5,340,0,0,1
5,9000,1,1,0
```

If the teacher got one wrong, fix the line and compile again. You get a diff in the pull request, and the teacher isn't asked a second time.

An input has one label, because there is one right answer. Only outcomes that were measured (`by` is `metric`) can be there several times. The same case can end well today and badly tomorrow, and how often it does is what a network should learn.

[Compiling ahead of time](examples.md) records labels by default, because its inputs are made up. Shadow mode only does it when you [ask for it](shadow-mode.md).

## What breaks the build

The compiler checks frozen weights. Your build fails if:

- there are no weights for this declaration
- the weight file is damaged
- the weights belong to an older version of the declaration
- an input or output feature was renamed, reordered or rescaled

The declaration is hashed: name, types, description, names of the eval suites, laws and goals, and network size. Change any of them and you need new weights. You can move the function to another module without retraining.

## The network

It has two layers: one hidden layer with ReLU, and an output that is a sigmoid for flags or left as it is for numbers. The hidden layer has 16 neurons unless you ask for something else. You can also let the network [find its own size](growing.md). Then it may have up to three hidden layers, and see its inputs [in pieces](growing.md#from-facts). The forward pass is plain Rust without `unsafe`, and it doesn't allocate in a frozen build.

## Why a call is so fast

The ticket function from the [quickstart](quickstart.md) takes 11 nanoseconds per call on a 2-core cloud machine. It used to take 51. Nothing about the answers has changed, not a single bit of them, because each neuron still adds the same numbers in the same order. So the proofs, checks and weights from before are still valid. What's different:

- **The size is known when your program is compiled.** There are no loops left for the usual network, only the additions and multiplications themselves. [RTNeural](https://arxiv.org/abs/2106.03037) does that for audio.
- **Up to 16 neurons take the next input together.** One after the other, each would have to wait for its own sum, and a processor can do several things in the meantime. The weights are put into the order for that while your program is compiled.
- **Nobody computes a probability that nobody asks for.** A yes or no only depends on whether it's above one half, and an option on which one is the highest. Both can be seen before the last step, and that step takes as long as the rest of the network.

If you write your own `FeatureDecode`, say in `ASKED` what it looks at. Otherwise it gets the probabilities, which takes about twice as long. With `Asked::Largest`, an eval case also counts as passed if its option is the likeliest, even if none is above one half. `#[derive(Features)]` does all that for you.

A program for processors with AVX2, built with `RUSTFLAGS="-C target-cpu=x86-64-v3"`, needs 9 nanoseconds in place of 11, and a fifth less time for learning. The results are the same.
