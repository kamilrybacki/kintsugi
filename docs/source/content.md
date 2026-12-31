<!-- page: worm | Start with a worm | What a nematic function does, learns and keeps, explained with a worm on a plate -->

# Start with a worm

The first brains belonged to small worms, and what they did was steer. It still works: *C. elegans* finds its food with 302 neurons, and a robot vacuum finds the dust with even less. Neither has a map. Both take the same small decision over and over: go on, or turn around?

That makes a worm a good way to see what a nematic function is. These are fourteen of them. Drag the salt, tap the plate to put something in their way, or change what salt has meant to them.

<!-- live: worm -->

They come from [examples/worm](https://github.com/kamilrybacki/nemalite/tree/main/examples/worm), which also draws one in your terminal:

```sh
cargo run --release -p worm
```

## It steers

A worm doesn't know where it is. These three values are all it has:

```rust
{{../../../examples/worm/src/dish.rs#sensed}}
```

For a robot vacuum it would be dust, more or less of it than before, and the bumper. One answer comes out:

```rust
{{../../../examples/worm/src/lib.rs#declaration}}
```

Every five seconds the worm asks whether to turn around. It can't choose where it ends up when it does: it backs up, curls and leaves in any direction. If it does that more often when things get worse, it still arrives.

## It learns

What salt means depends on the life a worm has had. Where it has found food near salt, it looks for salt. Where it has starved in salt, [it stays away from it](https://pmc.ncbi.nlm.nih.gov/articles/PMC6744849). The nerves are the same, only the experience is different.

Here, experience is a list of labels. Forty worms crawl about without knowing anything. After each step they look back: half a minute later, was there more to eat or less?

```rust
{{../../../examples/worm/src/bin/life.rs#experience}}
```

That gives 835 labels. One worm learns that food is where the salt is, and the other that it's where the salt isn't. Everything else is the same.

![Two worms on the same plate for an hour. The one that has found food in salt before crawls to the salt and stays there. The one that has starved in salt leaves it and crawls everywhere else.](images/worm.svg)

This is what happens to 2,000 worms in an hour, on plates that they have never seen:

| | Mean salt | Time where the salt is |
|---|---|---|
| Never taught, turns around at random | 20 mmol/l | 15% |
| **Has found food in salt** | 92 mmol/l | 95% |
| **Has starved in salt** | 1.5 mmol/l | 0.4% |
| An `if`: turn around when there's less salt | 94 mmol/l | 96% |

The `if` in the last line is just as good. If you can write it, write it. The point is that nobody wrote the other two: they come from looking back. Most decisions worth a network are of the kind where you know afterwards whether it was right, but can't say the rule.

## It has reflexes

Some things aren't up for discussion. When something touches a worm's nose, it turns around, and no experience with salt changes that. In the forty lives above, a touch is rare. A network could well learn to ignore it.

So it isn't learned. It's a law:

```rust
{{../../../examples/worm/src/lib.rs#law}}
```

Both worms have it. It is proven for every amount of salt and every change of it, and without the proof there are no weights. [How laws work](#laws)

## It keeps what it has learned

This is where the worm stops being a good example. It forgets, and what it has learned goes with it.

A nematic keeps it. That's a liquid whose long molecules line up like threads. As long as you pull at them, they turn. But there are displays in which they [stay as they are when the power goes off](https://patents.google.com/patent/HK1069640B/en), so the picture stays as well.

A nematic function has the same two states:

| | Liquid | Solid |
|---|---|---|
| In code | `turn_when_fed::unfreeze()` | `turn_when_fed(sensed)` |
| Labels | move it | can't reach it |
| Training code | in the build | not in the build |
| Where it is | in memory | in `.nemalite/`, 372 bytes |

`freeze` turns one into the other, if every law is proven and every eval case passes. The same labels always give the same bytes. So you can look at what a function has learned, go back to what it knew last week, and be sure that nothing changes while nobody is looking.

## The parts again

| A worm, a robot vacuum | A nematic function |
|---|---|
| Salt at the nose, dust under the brush | [the input](#quickstart-describe-the-input) |
| Go on or turn around | [what it returns](#examples) |
| What came of it | [labels](#teachers), also [while the program runs](#shadow-mode) |
| Nose touched, bumper pressed | [a law](#laws) |
| — | [freezing](#how-it-works-freezing) |

The [quickstart](#quickstart) does the same with support tickets.

> The numbers of the worm are real: about 1 mm long, 0.2 mm per second, on a plate of 9 cm. The rest is a simulation in 150 lines. The idea to begin with steering comes from *A Brief History of Intelligence* by Max Bennett.

<!-- page: quickstart | Quickstart | From an empty project to a frozen function, with a small program that does the training -->

# Quickstart

Try the complete [ticket classifier](https://github.com/kamilrybacki/nemalite/tree/main/docs/source/example) with Git and a recent stable Rust toolchain. The first run downloads the dependencies. Training uses a local teacher and needs no API key.

```sh
git clone --depth 1 https://github.com/kamilrybacki/nemalite.git
cd nemalite/docs/source/example
cargo run --release --bin tune --features tune
cargo run --release
```

The first command with Cargo trains and verifies the network. The second builds the application without the trainer and prints `Wake someone up.` for a simulated outage.

To build it yourself, start in an empty directory and follow the steps below.

> Nemalite is a proof of concept and isn't on crates.io. Depend on the repository instead.

## Add the dependencies

`nemalite` goes into every build. `compiler` does the training and only comes along with the `tune` feature.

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

A law has to hold for every ticket there could ever be, including the ones your tests don't cover. Nemalite proves it before it lets you ship.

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

You now have a weight file in `.nemalite/artifacts/` and an entry in `nemalite.lock`. Commit both.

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

<!-- page: self-learning | A program that learns | Start with a function that knows nothing, tell it how it went, and let it remember. In three steps -->

# A program that learns

You don't need labels, a teacher or a build with weights to begin with. A function can start out knowing nothing but its laws, and learn while it works.

This one has seen two drawings of each sign. Draw something, and if it gets it wrong, tell it. It trains again on the spot:

<!-- live: signs -->

[signs.rs](https://github.com/kamilrybacki/nemalite/blob/main/docs/source/playground/src/signs.rs) has the whole function. The rest of this page is about one that learns inside your program.

## 1. Declare what goes in and what comes out

```rust
{{../../../examples/self_learning.rs#program}}
```

`#[derive(Features)]` makes both types readable for a network. A number needs its range. An enum is one option out of several.

## 2. Say where it may remember things

```rust
{{../../../examples/self_learning.rs#learn}}
```

That's all the setup there is. The program needs `nemalite` and `compiler`, both with the feature `online-tuning`. No `build.rs`, no other binary, no source code next to it.

## 3. Decide, and say what would have been right

```rust
{{../../../examples/self_learning.rs#decide}}
```

If you only know what an answer has cost, or if somebody says it hours later, there's [a way for that](#feedback), too.

## What becomes of it

This is [`examples/self_learning.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/self_learning.rs), started twice. Nobody has written down what works. It only shows in what it's told:

```text
Run 1
decisions  wrong in the last 200
      200                   6.5%
      400                   3.0%
      600                   1.0%
      800                   0.0%
     1000                   0.5%

Run 2
decisions  wrong in the last 200
      200                   0.0%
```

The network it ends up with has 700 bytes. A payment was never repeated in between, not even at the start: until there are weights with a proof, the law answers in place of the network.

## What happens in the background

1. Each decision that was told how it went is written to the folder, and becomes a label.
2. After the first ten, and then whenever there are a twentieth more, a new network is trained on another thread. If the one in use makes more mistakes than it should, that happens sooner. If it got everything right lately, it waits three times as long. The new one starts from what the one in use knows, which saves half of the work. Your program doesn't wait for any of it.
3. It learns from everything that still holds, see [below](#self-learning-when-the-world-changes).
4. The new network takes over if it passes every eval case and if every law is proven for it.
5. After a restart, everything goes on from the folder. If the program is killed, it only loses what it was told in the last moment and hadn't written yet.

It remembers the last 20,000 decisions. `compiler::install_in` lets you change that and everything else, and add a [teacher](#teachers).

## When the world changes

What was right last month can be wrong today, and nobody says when that happened. So each time, Nemalite finds out how far back it's worth looking. It trains small networks on all decisions, on the newer half, the newer quarter and so on, and asks each about the very newest ones, which it hasn't seen. The longest memory wins that isn't measurably worse than the best. After a sudden run of mistakes, only the last few decisions are in that exam, because they are the ones that know about the change.

Nothing is deleted. If the old days come back, the next network remembers them.

If you have labels by a [teacher](#teachers) as well, they can be out of date, too. Then they count less, up to 64 times less than what your program says, or not at all.

**It only forgets if your program says how at least half of its decisions went.** Somebody who only reports mistakes, or only checks the alarms, doesn't mention what else is still right. Nemalite can't tell that from a changed world, so it plays safe and keeps everything. Only decisions made with `decide` are counted, so use it also where you won't have anything to say.

How well that works is on the page [Compared with others](#compared).

## How light it is

| | |
|---|---|
| Libraries it brings along | 9 |
| Added to the size of the program | 0.8 MB |
| All of the learning in run 1, 1,000 decisions | about 0.4 seconds of one CPU core |
| Another 1,000 in run 2 | about 0.4 seconds |
| A clean build of the libraries, on two cores | 10.5 seconds |

## Before you ship it

- **Laws first.** Whoever tells it how a decision went can change what it does. Laws hold anyway, so state everything that must never happen.
- **At first it guesses.** Until the first network has passed the eval cases, answers come from one that has just begun. If that's too risky, start with [labels](#cli) or keep your old code next to it.
- **The folder contains live inputs.** Treat it like a log. For a [sealed](#sealed) function it's encrypted.
- **The folder doesn't grow forever.** It keeps the latest 20,000 decisions. Older ones are thrown away while the program runs, before there are three times as many.
- **One program per folder.** Two that write to the same one don't hear of each other.
- **Another declaration starts anew.** What it knows belongs to the exact description, types, eval suites and laws. To take old decisions along, use `cargo nemalite learn`.
- **Nobody can review it.** Weights that learn in production aren't in your repository. If that matters, let production only [keep a log](#feedback-in-production), and train where the source code is.

<!-- page: cli | Command line | Set up `cargo nemalite`, label, freeze and check. All commands, exit codes and JSON output -->

# Command line

`cargo nemalite` labels, trains, checks and proves your functions. It needs no code of its own per function, and everything it does is stored in files you can review.

## Set it up

Your functions live in your crate, so the command does too. Merge this into `Cargo.toml`:

```toml
{{../../../plugins/nemalite/skills/nemalite/assets/Cargo.toml}}
```

List your functions in `src/bin/nemalite.rs`:

```rust
{{../../../plugins/nemalite/skills/nemalite/assets/nemalite.rs}}
```

Add the `build.rs` from the [quickstart](#quickstart), and this to `.cargo/config.toml`:

```toml
{{../../../plugins/nemalite/skills/nemalite/assets/config.toml}}
```

The functions have to be in a library target (`src/lib.rs`), because a binary can't import from `main.rs`.

## From declaration to weights

```sh
cargo nemalite sample needs_attention -n 150 > sample.csv
# fill in the last column
cargo nemalite label needs_attention sample.csv
cargo nemalite freeze needs_attention
```

`sample` prints inputs without an answer. Rows that a [law](#laws) decides are filled in already. Who answers the rest is up to you: a person, a script that reads old decisions, or a language model with `cargo nemalite ask`.

If the labels aren't enough, `freeze` stores nothing and tells you what to do next:

```text
my_package::health::needs_attention: not frozen
  150 labels
  problem: 1 of 7 eval cases fail
  problem: cpu=97 errors_per_minute=50 in_maintenance=false should give value=true, gives value=0.022
  next: cargo nemalite sample needs_attention --near-failures
```

Here, 60 more labels close to the failing case were enough:

```text
my_package::health::needs_attention: frozen
  372 bytes, 210 labels, 7 of 7 eval cases pass, 1 of 1 law proven
  next: commit `.nemalite/` and `nemalite.lock`
```

## Commands

| Command | What it does |
|---|---|
| `status` | shows the state of every function and the next step |
| `sample <function>` | prints inputs to label, `--near-failures` picks them close to failing cases |
| `label <function> <csv>` | records labels, newer ones replace older ones. With `--replace`, all others are forgotten. `--by person` says who has labelled, and `--from mail` [where they are from](#goals-labels-that-belong-together) |
| `labels <function>` | prints the recorded labels |
| `learn <function> <log>` | turns what became of [decisions](#feedback) into labels |
| `review <function> <log>` | prints decisions that a person should look at |
| `judge <function> <log>` | has a language model judge open decisions, needs the feature `compiler/openai` |
| `ask <function>` | has a [language model](#teachers) label inputs, needs the feature `compiler/openai` |
| `freeze [function]` | trains, proves the laws and stores the weights |
| `check [function]` | fails unless labels, cases, laws and weights fit together, changes nothing |
| `prove [function]` | has [Lean](#lean) confirm the laws |
| `watch` | draws how [shadow mode](#shadow-mode-watch-it-learn) is going, live |
| `call <function> <values>` | tries one input: `call needs_attention 50 400 false` |
| `key` | makes a key for [sealed](#sealed) functions, needs the feature `compiler/sealed` |

Without a function name, a command goes through all of them.

## In CI

```sh
cargo nemalite check
```

It trains again from the recorded labels and compares the result with the committed weights, byte by byte. It also fails if the labels are missing, or if an eval case or a law no longer holds.

If your labels can't be in the repository, `--without-labels` checks only the cases and laws. Or [seal](#sealed) them.

## In scripts

With `--json`, stdout is a single object. The exit code is 0 if everything is fine, 1 if a function isn't, and 2 if the command was wrong.

<!-- page: how-it-works | How it works | The two builds, how training and freezing work, and why weights are reproducible -->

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

Some labels say how things should be, and others say what really happened: labels by people, [feedback](#feedback), and what a metric has measured. Facts are few and never tidy. A small network that learns them on its own picks up some of the noise, and a different part of it with every start. So from 40 facts on, it gets masters:

1. Three kinds of boosted trees, three kinds of networks and a straight line learn from the facts. Some are careful, and others learn everything by heart. There are eight of each. Every one of them leaves out an eighth of the facts, and is only asked about those.
2. They form a council. Whoever is right about facts it hasn't seen gets more of a say.
3. Nemalite makes up 10,000 inputs or more, each from a fact and one that is like it, and asks the council about them.
4. The network that ships learns from all of that. There is plenty of it now, and most of the noise is gone.

The masters never ship. Together they would be thousands of times too big, and most of what they know [fits into a small network](https://www.cs.cornell.edu/~caruana/compression.kdd06.pdf). [Compared with others](#compared) shows what that is worth.

It takes seconds and not milliseconds: about 10 for 3,000 facts with 10 inputs, on one core. A program that learns [while it runs](#self-learning) doesn't have that time, so there it works without masters. `cargo nemalite freeze` asks them.

## Same labels, same bytes

Weights are a pure function of their labels. The order in which the labels arrived doesn't matter. Neither does the machine: training avoids the system's math library, because those disagree in the last digits. CI trains the same network on Linux, macOS and Windows and compares the bytes. The WebAssembly build behind the [playground](#playground) gets the same check.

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

[Compiling ahead of time](#examples) records labels by default, because its inputs are made up. Shadow mode only does it when you [ask for it](#shadow-mode).

## What breaks the build

The compiler checks frozen weights. Your build fails if:

- there are no weights for this declaration
- the weight file is damaged
- the weights belong to an older version of the declaration
- an input or output feature was renamed, reordered or rescaled

The declaration is hashed: name, types, description, names of the eval suites, laws and goals, and network size. Change any of them and you need new weights. You can move the function to another module without retraining.

## The network

It has two layers: one hidden layer with ReLU, and an output that is a sigmoid for flags or left as it is for numbers. The hidden layer has 16 neurons unless you ask for something else. You can also let the network [find its own size](#growing). Then it may have up to three hidden layers, and see its inputs [in pieces](#growing-from-facts). The forward pass is plain Rust without `unsafe`, and it doesn't allocate in a frozen build.

## Why a call is so fast

The ticket function from the [quickstart](#quickstart) takes 11 nanoseconds per call on a 2-core cloud machine. It used to take 51. Nothing about the answers has changed, not a single bit of them, because each neuron still adds the same numbers in the same order. So the proofs, checks and weights from before are still valid. What's different:

- **The size is known when your program is compiled.** There are no loops left for the usual network, only the additions and multiplications themselves. [RTNeural](https://arxiv.org/abs/2106.03037) does that for audio.
- **Up to 16 neurons take the next input together.** One after the other, each would have to wait for its own sum, and a processor can do several things in the meantime. The weights are put into the order for that while your program is compiled.
- **Nobody computes a probability that nobody asks for.** A yes or no only depends on whether it's above one half, and an option on which one is the highest. Both can be seen before the last step, and that step takes as long as the rest of the network.

If you write your own `FeatureDecode`, say in `ASKED` what it looks at. Otherwise it gets the probabilities, which takes about twice as long. With `Asked::Largest`, an eval case also counts as passed if its option is the likeliest, even if none is above one half. `#[derive(Features)]` does all that for you.

A program for processors with AVX2, built with `RUSTFLAGS="-C target-cpu=x86-64-v3"`, needs 9 nanoseconds in place of 11, and a fifth less time for learning. The results are the same.

<!-- page: growing | Growing networks | A network that finds its own size the way evolution would, before it ships or while it runs -->

# Growing networks

A network has one hidden layer with 16 neurons unless you say something else. If you'd rather not guess, say `auto`:

```rust
{{../../../examples/growing.rs#declare}}
```

The network now finds its own size. Everything else stays as it is: the same commands, the same files, the same calls. Functions without `auto` keep their size and their weights.

## How it finds its size

`freeze` lets networks evolve:

1. It starts with five networks. They have 1, 2, 4, 8 and 16 neurons.
2. Every generation brings up to eight new ones. Most descend from one that did well and differ from it in one thing: a few more neurons, a neuron split in two, a new layer, a few neurons fewer, or just more practice. Some have two parents side by side in one body, and one in ten starts from nothing.
3. Children keep what their parents know. Nobody listens to a new neuron yet, and a new layer only passes on what it gets. So a child that has grown first answers exactly like its parent, and training decides what becomes of the new part.
4. Everybody learns from four fifths of the labels and is graded on the rest. If there are fewer than 5,000 labels, that happens up to five times with other labels in the exam. Otherwise luck would pick the winner.
5. A network survives as long as no other one is both smaller and better.
6. [Laws](#laws) take part from the beginning. In every generation the best candidate is searched for inputs that break one, and everybody has to learn from what turns up.
7. After five generations without a better network, neurons are only taken away.

The smallest network that isn't measurably worse than the best one then learns from all labels. If that leaves two or three neurons of a wide layer outside of a [group of four](#how-it-works-why-a-call-is-so-fast), it gets one or two more first, because ten neurons can take longer than twelve. It has to keep every law and pass every eval case, like any other network. If it can't, the next bigger ones get a try.

There are never more than three hidden layers with 64 neurons each. The search is as [reproducible](#how-it-works-same-labels-same-bytes) as the rest: the same labels give the same family tree and the same bytes.

`freeze` tells you how it went. This is a function from the [receipts](#receipts) example, which had 16 neurons before:

```text
receipts::decisions::looks_like_total: frozen
  372 bytes, 5480 labels, 4 of 4 eval cases pass, 0 of 0 laws proven
  its shape is 18 → 4 → 1
  found it in 12 generations with 93 networks: 18 → 16 → 1, 18 → 8 → 1, 18 → 5 → 1, 18 → 4 → 1
```

## From facts

If the labels are [facts](#how-it-works-when-the-labels-are-facts), nothing evolves. The masters know the answers to as many inputs as anybody wants, so it's quick to see how much of that a network of some size has understood. The first four of these have a try. If the largest one is the only one that has understood enough, or if none of them has, the next one has its turn, too. The smallest one that has understood about as much as any of the others ships:

| Pieces for each number | Cuts | Neurons |
|---|---|---|
| none | | 16 |
| 4 | | 16 |
| 4 | | 16 and 16 |
| 6 | | 32 and 32 |
| 6 | 64 | 32 and 32 |
| 6 | 256 | 64 and 32 |

**Pieces** are for steps. A network with few neurons draws smooth lines, but many decisions have thresholds: from this age on, below that price. So a number is cut into pieces, each with about as many of the facts. A piece is 0 for every value before it, 1 for every value after it, and in between it says how far the value has come. The idea is [from here](https://arxiv.org/abs/2203.05556), and it makes small networks much better: 16 and 16 neurons that see 4 pieces follow their masters as closely as 64 and 32 without.

**Cuts** are for names. Some numbers don't say how much of something there is, but who it is: a school, a machine, a postal code. Number 17 has nothing to do with number 18, and a line from one to the other makes no sense. Trees find that out, because they cut wherever it helps. So a network that hasn't understood its masters gets a piece exactly where their trees have cut most, between two values that are next to each other. With a table of pupils whose class decides almost everything, that takes a network from 8.7% wrong to 1.6%.

```text
31 → 107 pieces → 32 → 32 → 1
```

If there are [laws](#laws), a network of any of these sizes [has room for them](#laws-a-law-that-is-built-in).

**If your labels are recorded outcomes, use `hidden = auto`.** On the [public tables](#compared) that's 16.6% wrong in place of 18.1% with 16 neurons. And only `auto` has room for laws.

## Does it help?

It was tried on the recorded labels of the seven functions in the repository's examples, and on ten other tasks from noise with nothing to learn to two spirals wound around each other. Each was learned from 200, 1,000 and up to 4,000 labels, five times each, and tested on labels that were kept apart:

| Neurons | Wrong, seven functions | Wrong, ten other tasks | Furthest behind the best one | Typical number of weights |
|---|---|---|---|---|
| 8 | 8.1% | 18.9% | 48.0 points | 102 |
| 16 | 8.1% | 16.1% | 48.9 points | 202 |
| 32 | 8.3% | 14.7% | 49.2 points | 403 |
| 64 | 8.5% | 14.0% | 50.9 points | 805 |
| `auto` | 7.8% | 6.9% | 1.2 points | 110 |

No fixed size is right for everything. The network that looks for its own was never more than 1.2 points behind the best of the others, whatever the task.

Two things to know about these numbers. On the seven functions the gain comes from a calmer way to train, which `auto` uses as well. Trained like that, 16 neurons get 7.7% wrong there, so all that `auto` does for them is to be two and a half times smaller. And one of the ten tasks has a number as answer. There, "wrong" means off by more than 2.5% of its range.

## While it runs

In [shadow mode](#shadow-mode), a network with `hidden = auto` starts with a single neuron and grows while it answers.

It never experiments on your callers. Next to the network in use, four rivals learn from the same labels, each with one mutation. Every new label is a test for all of them before it is a lesson. A rival takes over once it has done better on them, and a bigger one has to be clearly better. The rest go, and the next four come.

This is [`examples/growing.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/growing.rs), shortened. It learns which rooms are comfortable, first in winter and then in summer too:

```text
readings  right  network
       0     0%  3 → 1 → 1
      54    83%  3 → 3 → 1
      84    88%  3 → 3 → 3 → 1
     258    94%  3 → 3 → 3 → 3 → 1
     457    96%  3 → 3 → 2 → 3 → 1
     936    98%  3 → 3 → 1 → 3 → 1
          from here on, summer too
    6135    96%  3 → 3 → 1 → 2 → 1
    6847    97%  3 → 7 → 1 → 2 → 1
    7736    99%  3 → 5 → 1 → 2 → 1
    8527   100%  3 → 6 → 1 → 2 → 1

winter                                  summer
·····································   ·····································
·····································   ·····································
·····································   ·····································
············####·····················   ····················########·········
··········#########··················   ··················###########········
·········###########·················   ·················#############·······
········############·················   ··················###########········
·········##########··················   ···················#########·········
············#####····················   ·····································
·····································   ·····································
·····································   ·····································
```

Temperature goes from left to right and humidity from bottom to top. `#` is what the network calls comfortable.

Ten tasks were streamed one label after the other. For the first 200, a network that starts with one neuron got 24.9% wrong and one with 16 neurons 24.0%. From label 2,000 to 4,000 it was 3.8% against 6.9%, with about the same number of weights.

The `stats` that come with an answer have the current `shape`, and `cargo nemalite watch` lists what changed and when. `freeze()` doesn't take over the network that grew while the program ran. It starts over from the labels, so that the result doesn't depend on timing.

## With feedback, while it runs

A [program that learns](#self-learning) from what becomes of its decisions evolves in another way, because every decision may change what it should be. It starts with 16 neurons. Whenever there is half as much more to learn from, or after the world has changed, it tries a few mutations: twice or half as wide, a layer more or less, more or less careful with single facts, and looking at fewer or more of the inputs. Each is judged by facts that it hasn't seen. A bigger network has to get more of them right, a smaller one only has to be about as good.

There are at most three layers with 32 neurons each. On the [streams](#compared) that nobody had seen before, such networks were as often right as those with 16 neurons, 86.3%, with three quarters of the size and in twice the time. Two spirals wound around each other are hard for a single layer: there, 16 neurons got 6.6% wrong, and those that could grow 2.5%.

## What it costs

**Time.** For the seven functions, `freeze` took 0.3 to 1.7 seconds on a 2-core cloud machine. With 16 neurons and no search it's a fraction of that. `cargo nemalite check` builds the weights again and takes just as long. Nothing changes for a build that only embeds them.

**Speed, if it goes deep.** More layers take longer to compute. For the [pole](#balance), a shape of 4 → 3 → 5 → 6 → 1 takes 32 ns per decision, and one layer with 16 neurons 9 ns.

**Lean.** [Lean proofs](#lean) only cover networks with one hidden layer and without pieces so far. Nemalite's own proofs cover all of them.

**It trusts your labels.** The pole shows what that means. Its labels come from a few long runs, so the exam asks about situations that are much like those in the lessons. Of 30 networks that found their own size, the average one kept the pole up for 99.3% of the runs with shoves of 60°/s, and with 16 neurons it was 99.5%. At 80°/s it was 62% against 66%. If what counts happens after the answer, test for that and set the size yourself.

**It doesn't know where labels come from.** [Splicedock](https://github.com/kamilrybacki/splicedock) has a network that marks passages which give orders to a language model. What counts there is whether it recognizes attacks by an author it knows nothing of. With two neurons, a size that was chosen by hand, it marks 60% of them, averaged over ten collections of attacks that were left out one author at a time. Networks that found their own size mark 49% and are eight times bigger, because each of their exams has attacks by the same authors as the lessons. If your labels come from a few sources and new sources are what you care about, leave whole sources out when you test, and set the size yourself.

<!-- page: laws | Laws | State what must hold for every input, and what laws can and cannot express -->

# Laws

Eval cases check the inputs you thought of. A law covers all of them.

```rust
use nemalite::law::{Law, at_least, is, is_not};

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

The network is small enough to reason about as a whole. Nemalite computes the highest score it could give to any billing ticket. If that's still below the threshold, the law holds. If it can't tell, it cuts the range of inputs in half and looks at both parts again.

If you'd rather not rely on Nemalite alone, let [Lean](#lean) check the proof as well.

The calculation includes the rounding errors of the code that ships. The slowest proof in the experiment above took 0.05 ms.

## A law that is built in

Learning a law from examples is hard if there are many inputs, because it has to hold for combinations that nobody has ever seen. With `hidden = auto`, a network doesn't have to. If it hasn't learned a law by itself, it gets a neuron more, a guard:

- It's 1 where the law applies, down to the last bit, and 0 everywhere else.
- It speaks louder than all other neurons together can. How loud that is follows from the same calculation as the proof. So the proof is certain to succeed.
- Next to the edge there is a narrow strip where it already has a little to say, half as wide as the way to the closest label and at most 1% of what the labels span.

On [public tables](#compared-keeping-a-rule) with up to 100 inputs, networks without guards refused 23 of 26 laws. With them, none of these was refused, and none of 62 others. A network with a fixed number of neurons has no room for a guard, so it still learns laws from examples.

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
- For a network with a fixed number of neurons, keeping a law gets harder with every input, and so does the proof. If it doesn't work out, `freeze()` tells you which law it was. With `hidden = auto`, laws are [built in](#laws-a-law-that-is-built-in).

<!-- page: goals | Goals | Say what a network should be good at: metrics, limits for them, and what to make as small as possible -->

# Goals

Without anything else, a network makes as few mistakes as it can, and all mistakes are equal. Often they aren't. Overlooking an outage is worse than a false alarm, and an outage with 9,000 users is worse than one with 20.

A goal is a metric and what should become of it. You list goals next to the laws:

```rust
{{../../../examples/goals.rs#declare}}
```

`freeze` looks for a network that keeps all limits. Within them, it makes the sum of everything that you minimize as small as it can. It's the same whether you write that sum as one goal or as several, so a factor in front of one of them counts. If it can't keep a limit, it refuses and says by how much it missed.

## Metrics

| Metric | What it measures |
|---|---|
| `misses()` | of the inputs that deserve a yes, the share that gets a no |
| `false_alarms()` | of the inputs that deserve a no, the share that gets a yes |
| `mistakes()` | the share of wrong answers, for every kind of flag or option |
| `error()` | how far a number is off, on average |
| `share(f)` | the share of answers for which your function says yes |
| `mean(f)` | the mean of what your function returns for each answer |
| `bytes()` | the size of the weights, for networks with [`hidden = auto`](#growing) |

Your functions get the input, the right answer and the given one. They read the input by the names of its features, as in `ticket.flag("mentions_outage")`.

You can narrow a metric down and combine it with others:

| Write | And |
|---|---|
| `.weighted_by("affected_users")` | each input counts as much as this feature says |
| `.when(at_least("affected_users", 1000.0))` | only these inputs count, with the conditions of a [law](#laws) |
| `share(f).among(g)` | only answers for which `g` says yes count |
| `misses() * 10.0 + false_alarms()` | a miss is ten times as bad |

This is the share of alarms that are for nothing:

```rust
fn few_for_nothing() -> Goal<bool> {
    share(|_, urgent: bool, _| !urgent)
        .among(|_, _, answer: bool| answer)
        .at_most(0.1)
}
```

A metric becomes a goal with `at_most(0.01)`, `at_least(0.95)`, `minimize()` or `maximize()`.

## How sure a limit is

A limit is about every input to come, not only about those with a label. If a network misses 11 of 1,117 labelled outages, that's 1%. Of all outages it may still miss a few more, and you'd find out when it does. So Nemalite asks for something to spare: as much as it takes to be 95% sure. How much that is depends on how many labels the limit looks at. For `misses()`, those are the ones that deserve a yes:

| Labels that deserve a yes | How many a network may miss for "at most 1%" |
|---|---|
| 298 or fewer | nobody can be sure |
| 299 | none |
| 1,000 | 4 |
| 3,000 | 20 |
| 10,000 | 83 |

In a test, 100 groups of operators labelled 3,000 tickets each, about 1,100 of them urgent. We asked for at most 1% missed, and counted on 100,000 new tickets which networks missed more:

| Limit | Broken by | Missed on average |
|---|---|---|
| `misses().at_most(0.01)` | none of 100 networks | 0.40% |
| `misses().at_most(0.01).on_average()` | 33 of 100 networks | 0.90% |

Being sure isn't free. What's left to spare is paid for with false alarms, and more labels are the way to pay less. If a limit is only a rough idea, or if there are too few labels, write `.on_average()` behind it. Then it's enough if the labels keep it.

`freeze` prints the worst that could be behind a result:

```text
few_misses: 0.45% (5 of 1117, at worst 0.94%), at most 1%
```

The test behind it is the one by [Clopper and Pearson](https://doi.org/10.1093/biomet/26.4.404), and [Tong, Feng and Li](https://doi.org/10.1126/sciadv.aao1659) show why a classifier needs it. For a share the test is exact. With `.weighted_by(..)`, a few heavy labels count as few labels. For a `mean(..)` or a sum it's an estimate from how much the labels differ, so something that costs a lot and isn't in any label stays unknown. Of several limits, each one is 95% sure by itself.

## Labels that belong together

The tools of one server are described by the same person. A customer calls more than once, and a machine that is about to break fills the log of a whole night. Labels of the same origin resemble each other, and that makes an exam too easy. A network that has learned from nine tools of a server knows more about the tenth than about any tool of the next server.

So a label can say where it's from, in a column called `from`:

```text
error_rate,affected_users,mentions_outage,is_billing,=value,from
62.5,340,0,0,1,shop
5,9000,1,1,0,shop
0.2,12,0,0,0,mail
```

If the whole list is from one place, `cargo nemalite label is_urgent mail.csv --from mail` does the same. Then two things are different:

- **Nobody is graded on an origin that they have learned from**, neither the networks in the exams nor their masters.
- **A limit is about origins that nobody has seen.** How much there has to be to spare depends on how much the known ones differ. If something only went wrong with two of 40 customers, the next one can be like those two, so 1,000 labels say no more than 40 would.

`freeze` says how many there are:

```text
few_misses: 3.76% (151 of 4018 from 311 origins, at worst 4.96%), at most 5%
```

Here is what it's worth for 12,999 tools of 630 servers. The question is whether a tool changes something, and at most 5% of those that do may be missed. Five times, networks learned from four fifths of the servers and answered for the others:

| Labels | Missed | Harmless tools that were held |
|---|---|---|
| don't say where they're from | 6.5% | 12.1% |
| say which server they're from | 4.9% | 15.3% |

One group of 126 servers can still be harder than the others. In both rows, one of the five missed more than 11%. A limit is about all that will ever come, and not about the next few.

In a simulation with 40 customers, a quarter of whom are trouble, the limit was broken for later customers in 42 of 1,000 cases with `from`, which is what "95% sure" means, and in 151 without.

This takes many origins, and not only many labels. For "at most 5%", 59 origins are the least, even if nothing goes wrong in any of them. With a single one, nobody can be kept apart from it, and no limit can be promised for others. Names stay in the label file and never get into the weights. If they shouldn't be in your repository, use numbers.

## What a goal changes

[`examples/goals.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/goals.rs) trains the same function with different goals. The labels come from operators who agree on clear tickets, but not on those close to the line. These are the results on 100,000 tickets that nobody had seen:

| Goals | Affected users missed | Tickets missed | False alarms | Minutes lost per ticket | Wrong answers |
|---|---|---|---|---|---|
| none | 2.74% | 3.45% | 2.11% | 0.21 | 2.61% |
| at most 1% of tickets missed | 0.24% | 0.36% | 6.33% | 0.65 | 4.09% |
| the same `.on_average()` | 0.49% | 0.76% | 5.21% | 0.54 | 3.54% |
| a miss is ten times as bad | 0.27% | 0.43% | 6.19% | 0.64 | 4.03% |
| the two of `is_urgent` above | 0.13% | 0.64% | 7.59% | 0.66 | 4.98% |

Nothing is free. Fewer misses mean more false alarms. The last network overlooks more tickets than the one before, but only half as many people, because it's the small ones that it overlooks.

`freeze` tells you what you pay, and `nemalite.lock` keeps the results. So a diff shows what new labels did to them:

```text
  few_overlooked: 0.18% (at worst 0.72%), at most 1%
  little_trouble: 0.66
  wrong answers to labels it hasn't seen: 4.3%, without the goals 2.6%
```

## How it works

1. Five networks learn from four fifths of the labels each, and are graded on the rest. So every label is graded by a network that hasn't seen it. All metrics are measured there.
2. For each label Nemalite works out what a wrong yes and a wrong no would do to each goal. That is what is at stake. A limit that isn't kept gets more expensive, until it is.
3. If a mistake costs the same whatever the input is, there is nothing new to learn. The networks only draw the line between yes and no elsewhere, and [that is all it takes](https://cseweb.ucsd.edu/~elkan/rescale.pdf). With `.weighted_by(..)`, `.when(..)` or a function of the input that isn't enough. Then they learn again and lean away from the more expensive mistake, up to four times.
4. The network that ships learns from all labels, with what worked best. In the end its line moves to where it says yes to as many of them as the five networks did. Every network draws its line at a slightly different place, and the limit was measured for theirs.

With `hidden = auto`, the stakes also decide which networks survive. If a network of a fixed size meets all goals anyway, it comes out exactly as it would without them.

The same labels still give the same bytes. It takes longer, though. If the labels are facts, every exam has masters of its own, and it's two to four times as long as without goals. For 3,000 labels it's 0.6 seconds in place of 0.1, and 2.2 seconds if the cost of a mistake depends on the input.

## What to watch out for

- **A limit is about inputs like those with a label.** If tomorrow's outages look different, no test on today's can tell. [Feedback](#self-learning) can.
- **Labels that contradict each other cost a lot.** If 3% of your outages are labelled at random, no network can miss fewer than that, except by saying yes to almost everything. `freeze` would do it. That's why it prints the wrong answers with and without the goals, and why eval cases should have both answers.
- **What must never happen is a [law](#laws).** A goal is about most inputs, a law about all of them. Laws and eval cases always come first.
- **Mark facts as facts.** With labels [by people, feedback or a metric](#how-it-works-when-the-labels-are-facts), networks have masters, also those that sit the exams. Without them, they can be too sure of themselves to keep a tight limit if there are dozens of inputs.
- **Numbers don't lean.** For a function that returns a number, goals decide how much each label counts and whether the result is good enough. They don't make it guess higher or lower.
- **Keep your functions simple.** If they use `ln`, `exp` or the like, round the result, or [other machines may get other weights](#how-it-works-same-labels-same-bytes).

<!-- page: lean | Lean proofs | Have the laws proven a second time by Lean, and what that covers -->

# Lean proofs

Nemalite proves laws with its own code, and that code could have a bug. [Lean](https://lean-lang.org) is a proof assistant with a small kernel that has to accept every single step. Nemalite can write a network down for Lean and have its laws proven a second time.

```rust
{{src/bin/lean.rs#lean}}
```

With the [command line](#cli) set up, `cargo nemalite prove` does the same. Both need [Lean](https://lean-lang.org/install/) on your `PATH`, and a network with one hidden layer that sees its inputs as they are. So give `hidden` a number. Nothing changes for the code that calls `is_urgent`.

## What gets proven

For the ticket function, the file contains this theorem:

```lean
{{.nemalite/proofs/644e7519765e0631.lean#theorem}}
```

If the billing flag is set, the answer is no, whatever the other three inputs are. You can [open the whole file in the Lean editor](https://live.lean-lang.org/#url=https://raw.githubusercontent.com/kamilrybacki/nemalite/main/docs/source/example/.nemalite/proofs/644e7519765e0631.lean) and watch it being checked. `Rat` stands for all fractions, so that covers every finite number an `f32` can hold.

## How it works

Nemalite looks for the proof, and Lean only has to check it. The file brings everything along: the weights as exact fractions, a checker written in Lean, and a proof that the checker is right. It doesn't need Mathlib.

For the ticket function that makes 25 KB, and Lean is done in 3 seconds. The last line of the output lists what the theorem rests on. These are the three standard axioms of Lean:

```text
'is_urgent.law_1' depends on axioms: [propext, Classical.choice, Quot.sound]
```

As a test, 100 networks learned the phases of water in the [playground](#playground), each from other random examples, some of them wrong. Lean accepted all 100 proofs. If someone changes the weights in the file so that the law no longer holds, Lean refuses it.

## Make it a requirement

`LeanProver` fits wherever `BoundProver` does. With this, nothing is frozen unless Lean agrees:

```rust
let service = CompilationService {
    prover: LeanProver::default(),
    // the rest as before
};
```

Expect about two seconds per law instead of microseconds.

## Check it in CI

`save_proof` puts the file into `.nemalite/proofs/`. Commit it, and anyone can check it without Rust or Nemalite:

```sh
lean .nemalite/proofs/*.lean
```

## What Lean doesn't check

- **Rounding.** The theorem still holds if every neuron is a little off, and the file says by how much. That the 32-bit code stays within this tolerance is calculated by Nemalite and compared with real results in a test.
- **The copy.** Nemalite writes the weights into the file. It copies them exactly, but you have to take its word for it.
- **NaN.** It isn't a number, so the theorem says nothing about it.

<!-- page: sealed | Sealed weights | Encrypt weights and labels with a key of your own, and what that can't protect -->

# Sealed weights

Everything in `.nemalite/` can be read by anybody who has your repository, and the weights by anybody who has your program. If they shouldn't, seal the function. Its weights and labels are then only stored encrypted.

## Seal a function

Add the feature `sealed` to both crates, and the word to the declaration:

```toml
[dependencies]
nemalite = { git = "https://github.com/kamilrybacki/nemalite", features = ["sealed"] }
compiler = { git = "https://github.com/kamilrybacki/nemalite", features = ["cli", "sealed"], optional = true }
```

```rust
#[nematic_fn(
    behavior = "Decides whether an operator should look at a host.",
    eval_suite = [clear_cases],
    sealed
)]
pub fn needs_attention(health: Health) -> bool;
```

Make a key, keep it where you keep other secrets, and freeze again:

```sh
export NEMALITE_KEY=$(cargo nemalite key)
cargo nemalite freeze
```

`.nemalite/` now has `.sealed` files in place of the readable ones. What you committed before stays in the history of your repository. If that matters, take it out of there, or start with new labels.

**If you lose the key, the weights and labels are gone.** Nobody can bring them back.

## Give your program the key

Unlock the function when your program starts. Then a missing or wrong key is an error that you can handle:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    needs_attention::unlock()?;
    // from here on it's an ordinary function
    Ok(())
}
```

Without that, the first call does it, and panics if it can't.

The key comes from `NEMALITE_KEY`. To get it from somewhere else, such as a vault, hand it over before anything else:

```rust
nemalite::sealed::set_key(text.parse()?)?;
```

Unlocking took 84 µs for a network of 372 bytes. It happens once, and calls are as fast as before.

## Work with labels that you can't read

| Command | What it does |
|---|---|
| `cargo nemalite labels f > labels.csv` | writes them down for you, don't commit that file |
| `cargo nemalite label f labels.csv` | adds to them or changes them, as always |
| `cargo nemalite label f labels.csv --replace` | also forgets those that you've deleted from the table |

`check` needs the key too. In CI, put it into a secret.

`prove` has Lean check the proof, but doesn't keep it. The proof contains the weights.

## How it's done

- **The cipher is XChaCha20-Poly1305,** from a [library that has been audited](https://github.com/RustCrypto/AEADs/tree/master/chacha20poly1305). It also notices changes, so your program refuses a file that somebody has changed or replaced without the key.
- **The key also changes the training.** Otherwise anybody with your labels could make the same weights again, because [the same labels give the same bytes](#how-it-works-same-labels-same-bytes). That's still true, but now it takes the same key as well.
- **Your key is never used directly.** Weights, labels and the training each get one that is derived from it.

## What it can't protect

- **The source code.** Description, eval cases and laws are in there. Somebody who can read them can teach a similar network. So can somebody who has your labels, even if it won't be byte for byte the same.
- **A few facts.** The number of labels, neurons and laws stays readable in `nemalite.lock`, and so do the results for your [goals](#goals).
- **A program on somebody else's computer.** To work, it needs the key and the weights in memory. Whoever owns the computer can get them out. Sealing makes that harder, but not impossible.
- **What the function does.** On your own server nobody sees the weights, but people see the answers, and those are enough to copy a small network.

We tried the last one. A copy of `needs_attention` from the [command line](#cli) page learned from the answers to random questions, plain yes or no, five times each:

| Questions | Same answer as the original |
|---|---|
| 100 | 98.3% |
| 1,000 | 99.5% |
| 10,000 | 99.7% |

A limit on how much one caller can ask helps if a function is more complicated than this one. A simple rule can't be kept secret from people who may use it.

<!-- page: shadow-mode | Shadow mode | Learn from live traffic while the program runs -->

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
| `agreement` | Share of the last 500 live inputs it answered like the teacher, before learning from them |
| `eval_loss` | Mean loss over the eval suite |
| `pass_rate` | Share of eval cases that pass, 0 to 1 |
| `samples` | Live inputs learned from |
| `dropped` | Live inputs that were never learned from |
| `errors` | Learning steps that failed |
| `shape` | Layer widths. They only change with [`hidden = auto`](#growing) |

Look at `agreement` and `eval_loss` together. The eval suite never changes, so its loss can't tell you that your traffic has. Agreement can, but it only knows what came in lately.

## Freeze while running

After `freeze()`, the plain `is_urgent(ticket)` in the same process uses the frozen weights. Tuning carries on, but the plain function won't change until you freeze again. Next time you start shadow mode, it continues from the frozen weights.

## Let it freeze by itself

```rust
{{src/bin/llm.rs#auto}}
```

After every 1,000 new labels it trains fresh weights and sets aside up to 500 of the newest labels as a test. The new weights go in if they pass every eval case, keep every law and get more of that test right than the weights in use. Otherwise the old ones stay.

If your program finds out later how a decision went, it can [say so](#feedback), and needs no teacher for that.

This happens on the function's worker thread. Your calls don't wait, but learning does, and new inputs queue up meanwhile.

Weights are still written next to your `Cargo.toml`, so use this where the source code is. A program that restarts there picks up the last frozen weights without a rebuild.

## Watch it learn

`record_progress` makes the program write its scores, but no inputs, to `.nemalite/live/`. Git ignores that folder. With the [command line](#cli) set up, this draws them live in a second terminal:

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
{{src/bin/llm.rs#record}}
```

This writes live inputs to `.nemalite/labels/` when you freeze. It's off by default, because real inputs may not belong in your repository.

## Before you point it at production traffic

- Live inputs go to the teacher. If that's a hosted model, check what's in them first.
- Cargo unifies features. If anything in a build enables `nemalite/online-tuning`, it's on for the whole build. `cargo tree -e features` shows who asked for it.

<!-- page: feedback | Feedback | Tell a function what became of its decisions, so that it learns from people, metrics and a judge -->

# Feedback

A function learns what its description says. Then the world changes, or the description was never quite right. With feedback, the function hears what became of its decisions, and learns from that.

## Decide, and say how it went

`decide` answers like the function itself. The answer comes as a decision that you can tell something about:

```rust
let decision = is_urgent::decide(ticket);
if decision.answer {
    page_someone();
}
```

What you say depends on what you know. You can mix all of it.

**A person or your program knows what was right.**

```rust
decision.right();
decision.wrong();
decision.should_have_been(true);
```

Say it when the answer was right, too. A function that only hears of its mistakes takes them for the rule.

**A metric knows what each answer would have cost.** Any unit will do, minutes or euros, as long as it's always the same one. The bigger the difference, the more the decision matters.

```rust
decision.cost(|answer| match (answer, was_an_outage) {
    (true, false) => 5.0,
    (false, true) => minutes_down,
    _ => 0.0,
});
```

**Nobody has said anything.** The decision is reported as open once it's dropped. A person or a [language model](#feedback-a-language-model-as-judge) can look at it later.

If it takes hours until somebody knows, keep the decision as a short text, for example next to the ticket:

```rust
let text = is_urgent::decide(ticket).keep();
// Later, in this program or in another one.
is_urgent::recall(&text)?.should_have_been(true);
```

## In production

Turn on the feature `feedback` of `nemalite`. It adds no dependency and no training code. At startup, say where decisions go:

```rust
use nemalite::feedback::{FileLog, install};

install(FileLog::in_folder("decisions"))?;
```

This appends one line per decision to a CSV file. A decision takes less than a microsecond with it, and about 20 bytes. For anything else, such as a queue or a database, implement `Listener`.

Then bring the log to where the source code is:

```sh
cargo nemalite learn is_urgent decisions
cargo nemalite freeze is_urgent
```

`learn` turns everything that was said into labels. It also tells you how the function does out there, and what became of your [goals](#goals) on real decisions:

```text
500 decisions: 165 judged, 0 with costs, 0 with a score, 335 open
right in 90.9% of the 165 that can be told
165 labels added, 0 changed, 1165 in total
next: cargo nemalite freeze is_urgent
```

Laws and eval cases still come first. If feedback says that a case is wrong, `freeze` refuses, and you decide which of them to change.

## People

`review` picks open decisions that are worth a look. Half of them are the ones the function was least sure of. The others are drawn at random, because a function can also be sure and wrong.

```sh
cargo nemalite review is_urgent decisions -n 50 > review.csv
# fill in the last column
cargo nemalite label is_urgent review.csv --by person
```

## A language model as judge

```sh
cargo nemalite judge is_urgent decisions -n 200
```

It asks the same model as [`ask`](#teachers), and it needs the feature `compiler/openai`. Three things keep it honest:

- **It has to pass an exam.** Among the questions are all eval cases and up to 100 decisions that people have judged. Below 80% right answers nothing is recorded. `--pass` changes that.
- **It isn't told what the function said.** Otherwise it can tend to agree, as you see below.
- **It never overrules anybody.** What a person, your program or a metric has said about an input stays.

How good a judge is depends on your description. We asked DeepSeek's `deepseek-flash` about support tickets in December 2026:

| | The description says where the line is | It leaves that open |
|---|---|---|
| Right answers, 200 tickets of all kinds | 100% | nobody can tell |
| Right answers, 200 close calls | 100% | nobody can tell |
| Answers that change if you ask again | not measured | 3.5% |
| Answers that depend on what it hears the function said | none of 200 | 12.5% |
| Tokens it wrote per answer | about 20 | about 240 |

So say in `behavior` where the line is. A judge then does it for next to nothing. If you can't say it, the judge has to make it up, and it's better to ask people.

It's one model and one kind of question. Try yours with [`examples/judge_check.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/judge_check.rs).

A judge only knows the description, too. So its labels count like those of a teacher, until people's answers show that networks do better with it.

## While the program runs

A [program that learns](#self-learning) needs one line. If you want a teacher as well, or weights next to your source code, set it up yourself:

```rust
{{../../../examples/feedback.rs#install}}
```

New weights learn from all feedback that [still holds](#self-learning-when-the-world-changes). They have to pass every eval case, and every law is proven again. With [goals](#goals), they also have to do better on the newest feedback, which is set aside for that. This is [`examples/feedback.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/feedback.rs). Its description says 40% failed requests and 2,500 users, but by now it's 30% and 4,000:

```text
decisions  looked at  wrong in the last 1000
     1000        173                   2.7%
     2000        381                   1.7%
     3000        593                   0.5%
     4000        803                   0.7%
     5000        994                   0.8%
     6000       1203                   0.3%
```

Decisions that nobody says anything about go to the teacher, as a judge with the same exam. If you don't want that, set `judge_passes_at: 101`. If there is no teacher at all, install `NoTeacher`.

## Why a few answers are enough

A teacher makes a thousand labels in no time. People look at a hundred decisions. If all labels counted the same, the hundred would be outvoted, even where the thousand are wrong.

So Nemalite tries what helps. It trains networks in which feedback counts 1, 4, 16 or 64 times as much as other labels, and asks each about feedback that it hasn't seen. The factor after which they know most about it is used. `freeze` prints it:

```text
  of the labels, 165 by feedback
  165 labels are facts and count 64 times as much as the other 1000: wrong for 1.2% of those it hasn't seen, before 9.7%
```

[`examples/feedback_sources.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/feedback_sources.rs) compares the sources. The function has 1,000 labels that follow the outdated description. A false alarm costs 5 minutes, a missed outage 60. These are means of ten runs, on 50,000 new tickets:

| What it hears | Wrong answers | Minutes lost per ticket |
|---|---|---|
| nothing | 4.26% | 1.98 |
| 100 decisions, added like any other label | 2.90% | 1.38 |
| 100 decisions that people have reviewed | 1.23% | 0.68 |
| 400 decisions that people have reviewed | 0.52% | 0.27 |
| 100 decisions with costs | 2.82% | 1.08 |
| 400 decisions with costs | 0.99% | 0.21 |
| 400 by a judge who is wrong about 1 in 20 | 1.89% | 0.97 |
| 50 by people and those 400 by the judge | 0.95% | 0.51 |

The reviewed ones are chosen as `review` does it. Those with costs are simply the next ones that came in, so there are fewer close calls among them.

## If all you have is a score

Sometimes you only know how well it went, such as how long a ticket stayed open. That says nothing about the other answer. To find out, the function has to try it now and then:

```rust
let decision = is_urgent::explore(ticket, 0.1);
// Much later. The more the better.
decision.scored(-minutes_open);
```

One in ten answers is the other one, on purpose. **Never where a law decides**, so say what must not happen before you turn this on.

From the scores Nemalite works out which answer would have been better. In the comparison above, 1,000 decisions with a score got the minutes lost down from 1.98 to 0.37, although most of the score depended on other things. The wrong answers only went from 4.26% to 3.12%: the rest are false alarms, which are cheap.

It takes at least 20 decisions that tried the other answer. With fewer, chance decides, and in our tests that made functions much worse. `learn` refuses then. If you can say what both answers would have cost, use `cost`, which doesn't need any of this.

## What to watch out for

- **Logs contain live inputs.** `FileLog` puts a `.gitignore` next to them, and nothing deletes them. The labels that `learn` makes end up in `.nemalite/labels/`, so look at them before you commit. For a [sealed](#sealed) function, log and labels are encrypted.
- **Whoever gives feedback can change the function.** If that's your customers, a few of them can teach it nonsense, and it counts for more than other labels. Laws and eval cases hold whatever anybody says, so put the limits there, and look at what `learn` adds. The text of a kept decision isn't signed, so don't hand it out either.
- **What people look at is what it learns.** If they only check the alarms, nobody ever finds a missed outage. `review` helps, because half of its rows are random.
- **Feedback can be wrong, too.** A click isn't always a judgement. If it's one person's opinion, use `label --by judge`.
- **Goals need answers, not scores.** A single score is mostly chance, so a limit such as "at most 1% missed" can't be measured with them.
- **On the command line, old feedback stays.** A [running program](#self-learning-when-the-world-changes) forgets what no longer holds. Labels in your repository are yours, so `freeze` uses all of them, and so does a program with `record_labels`. If the world has changed since, `label --replace` takes a list without the old ones.
- **Contradictions in feedback are settled by majority.** If the same input was right five times and wrong once, the five win. Outcomes of a metric that you add with `label --by metric` stay as they are, all six of them. What a person says with `label --by person` always wins, also in the network that learns while your program runs: a teacher can repeat the opposite as often as it wants.

<!-- page: teachers | Teachers | Where labels come from: language models, rules, your own service -->

# Teachers

The teacher supplies the right answers. Two come with Nemalite, and you can write your own.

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

> The adapter has been run against a real llama.cpp server. With a description that says where the line is, `deepseek-flash` got [400 of 400 tickets right](#feedback-a-language-model-as-judge). Other models and vaguer descriptions can do worse, so look at the cases it gets wrong before you trust the result.

### Settings

```rust
{{src/bin/llm.rs#llm}}
```

Nothing like `temperature` is sent unless you add it, because some models reject it. `OPENAI_EXTRA_BODY` adds fields without code, such as `{"temperature": 0}`.

If a server doesn't know JSON schemas, the teacher notices and asks for plain JSON.

Rate limits, server errors and malformed replies are retried, and `Retry-After` is respected. A wrong key or an empty account is reported right away.

## A rule you write

`MockTeacher` answers from a closure. Use it in tests, or to try things out as in the [quickstart](#quickstart).

## Your own

Anything that knows the answer can teach: a slow rule engine, an old service, a table of decisions people made. Implement `TeacherProvider`:

```rust
{{src/bin/custom_teacher.rs#custom_teacher}}
```

`InputSampler` draws the inputs, so you only add the label. If a teacher returns something that doesn't fit the declared features, it's rejected before training.

<!-- page: large-models | Next to a large model | Why a tiny network is the better choice for some decisions, and how it helps a language model with the others -->

# Next to a large model

Your hand is off the hot stove before your brain knows about it. The brain isn't too stupid for that decision, it's too far away. The spinal cord takes it, with a few nerves, and the brain gets to hear about it later.

Large networks are in the same position. They can answer nearly any question, and that is the wrong tool for one question with two answers that comes up all day.

## Why not one large network

- **It can be checked as a whole.** Showing that a network keeps a rule for every input is [an NP-complete problem](https://arxiv.org/abs/1702.01135). It gets hopeless with size, and it's a matter of microseconds for 16 neurons. That matters more than it seems. Of 200 small networks, 191 passed all tests, and 19 of those broke a rule for an input nobody had thought of.
- **It's there right away.** A call takes about 10 nanoseconds and stays in your process. You can afford it at every request, every tool call or every token.
- **It learns one thing.** Teaching a large model something new [can cost it what it knew before](https://arxiv.org/abs/2308.08747). Here the large model isn't touched. If the lesson was a bad one, you put a few hundred bytes back.
- **You can read what it was taught.** The labels are a table in your repository, and the same table gives the same bytes. A change in behaviour is a diff.
- **Nobody can talk it into anything.** It sees numbers and flags, never the text. An order that is hidden in a text is a few counts to it.

## What a large network is for

Everything else. A nematic function doesn't read a long text, knows nothing about the world and can't explain itself. It isn't a small language model. It's one decision that somebody has already understood well enough to say what goes in and what should come out.

## Four places for a reflex

**Before the model: is it needed at all?** Let the function answer what it's sure about and pass the rest on. With tickets, [a third answer for "not sure"](#advanced-ask-the-model-only-when-unsure) left 8.4% of them for the model, and none of the others was wrong. Asking cheaper models first is [an old trick](https://arxiv.org/abs/2305.05176), and it doesn't get much cheaper than this.

**In front of it: what does it get to read?** [Splicedock](https://github.com/kamilrybacki/splicedock) shows reviewers which passage of an MCP server looks like a hidden order. A network with 43 weights goes through all passages, up to 3,346 of them for one server, and picks forty. Only those are read by a language model. On 485 poisoned descriptions by authors that neither had learned from, the network alone marks 48%, both together 74%, with one false alarm in a hundred tools.

**Around it: what must never get in or out?** [sito](https://github.com/kamilrybacki/sito) takes passwords and keys out of everything that an agent reads. Most of that is fixed rules. The network decides about the strings that no rule knows.

**Inside of it: is something going wrong right now?** In [odruch](https://github.com/kamilrybacki/odruch), a gate with 580 bytes reads the state of a small language model at every token. If somebody has slipped an order into a text and the model starts to follow it, the gate pushes back. After three lessons the model repeats 17 of 120 planted lies instead of 80. In plain chats it doesn't change a single answer out of 60. If you push all the time, without a gate, all 60 change.

## When it isn't worth it

If the large model is asked ten times a day, ask it. If the input is a text and no counts come to mind that would tell the answers apart, a small network won't find any either. And if you can write the rule in five lines, that's still the best network of all.

<!-- page: compared | Compared with others | Nemalite, random forests, boosting and online learners on the same streams of decisions, and when to take something else -->

# Compared with others

There are many ways to let a program learn a decision. Most of them are older than this one. This page compares them, with a benchmark that anybody can [repeat](https://github.com/kamilrybacki/nemalite/tree/main/bench).

- **It was more often right than everybody else here.** On 313 public tables that nobody had looked at, Nemalite gets 16.6% wrong. Of 14 others, the best one gets 17.2%: XGBoost, with settings that were tuned for each table. No lead is so small that it could be luck.
- **That goes for a network 7,000 times its size, too.** [TabPFN](#compared-a-network-that-has-seen-millions-of-tables) has learned from millions of tables before it sees yours, and gets 18.5%.
- **It's small and fast.** One answer takes 139 nanoseconds in a finished program, code and weights are 14 KB. XGBoost, the fastest and smallest kind of boosting, needs 298 nanoseconds and 24 KB.
- **It keeps its word.** It kept all 62 laws and never refused one. A limit was broken in 3 of 100 runs.
- **It keeps up when the world changes.** On streams of decisions, nobody here was more often right.

## What it takes to beat everybody

That's a big claim, so we wrote down what it takes before anybody had seen a table, together with the rule that decides which tables take part. Both were [published first](https://github.com/kamilrybacki/nemalite/commit/2d703cc):

{{bench:third-verdict}}

<!-- chart: gaps -->

Each line is one of the others: how many more wrong answers in 100 it gives than Nemalite. The bar says where that would be with other tables of this kind, 19 times out of 20. None of them reaches the golden line.

**It was the third exam.** In the [first one](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/first/summary.md), on 31 tables, boosting was ahead. In the second one, on 52, Nemalite was ahead of all 13 others, but it was a draw with TabPFN. Each time we looked at what went wrong and improved Nemalite until it did well there: first it got [masters](#how-it-works-when-the-labels-are-facts), [pieces](#growing-from-facts) and [guards](#laws-a-law-that-is-built-in), then more masters and [cuts](#growing-from-facts). After that, those tables say nothing about it any more, so new ones had to be found.

## On tables that nobody picked

The tables come from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), the data that packages for R bring along. They are about hospitals, harvests, elections, baseball players, brain scans and ketchup, and nobody collected them to compare how machines learn. A rule took all that fit, and another rule picked the question: the last column with a yes or a no, or else the last category, or else whether the last number is above the middle. Everybody learned from up to 1,000 rows and was asked about up to 1,000 others.

**How sure is that?** The lead doesn't hang on one table, nor on one package: whichever you leave out, it stays at half a point or more. It's there for the 142 tables with fewer than 1,000 rows (17.9% against 18.7% for the next best) and for the 171 larger ones (15.5% against 16.0%). The probabilities are better, too.

**Where others are better:** on 115 of the 313 tables, nobody was better than Nemalite, and on 226 it was at most a point behind the best of the 14, whichever that was. It's furthest behind where there is hardly anything to learn, or where a straight line does it: who got the Z in a [game of words](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/WordsWithFriends.html) (51% against 45% for logistic regression), or which of three groups of students somebody belongs to, judging by five traits of character (42% against 36% for a plain network). [All numbers](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/summary.md) are in the repository, for [every table](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/third/third.csv), too.

**Does it need to find its own size?** Yes. This is [`hidden = auto`](#growing-from-facts). With 16 neurons in one layer it's 18.1%, still ahead of everybody with default settings but CatBoost, and behind boosting that was tuned.

## How fast and how small

<!-- chart: map -->

The bigger the circle, the bigger the model. The share of wrong answers is that of the 313 tables, with default settings and with the best of 20 that were tried. The next column compares with whichever of the two is better. Time and size are for finished programs, in the middle over 52 other tables, and belong to the default settings:

{{bench:families}}

## A network that has seen millions of tables

[TabPFN](https://arxiv.org/abs/2207.01848) works in another way. It's one large network that has learned from millions of made-up tables how to read a new one. It takes your rows along with every question and never learns anything from them for good. It was made for up to 1,000 rows and 100 columns, and that's why nobody had more in this exam. Still, Nemalite was more often right on 168 tables, and less often on 76. In the exam before, with a Nemalite that knew less, it had been a draw.

**What comes out is something else, too.** TabPFN's weights are 103 MB. One answer takes about 15 seconds on one CPU core with its most exact setting, or 0.05 seconds each if you ask for 400 at once. It's made for graphics cards, which are much faster at that. Nemalite leaves you a function of 14 KB that answers in 139 nanoseconds, and it can have [laws](#laws).

This was the first version, from 2022. The newer ones are said to be better, but we can't download their weights here. So we don't know who would win.

## With few rows, and with many

This is from the second exam, with the Nemalite of that day and 52 tables from [PMLB](https://epistasislab.github.io/pmlb/), another public collection:

<!-- chart: rows -->

It was ahead with 50 rows and with 10,000, and with few rows the lead was larger. The more there is to learn from, the closer they get.

## Keeping a limit

Say at most 5% of all yeses may be missed. The others can do that too: you move the line between yes and no until the limit is kept in an exam, and hope. This is what happened on rows that nobody had seen, on those of the 52 tables with two classes and enough rows, 20 times each:

{{bench:limits-now}}

A line that just keeps the limit in the exam breaks it in a quarter to almost half of all cases. [Something to spare](#goals-how-sure-a-limit-is) fixes that for everybody, not only here. Nemalite does it without being told, and pays less for it: of all that keep the limit, it has the fewest false alarms.

## Keeping a rule

In many tables, all rows that one learns from obey some rule. We took the rule with at most two conditions that covers most rows, and asked everybody about 100,000 inputs that it's about. All their values do occur in the table, only not together.

{{bench:laws-now}}

All rows obeyed, and still most models break the rule somewhere. A test wouldn't have told, because no row shows it. If the rule is a [law](#laws), Nemalite never breaks it, and here it never refused either: a network that hasn't learned the law gets a [guard](#laws-a-law-that-is-built-in).

**Does a law cost anything?** On new rows it was 10.2% wrong with the law and 9.7% without. These rules were only found in up to 3,000 rows, and some of them don't hold for the others. A law is for what must be so, not for what happened to be so far.

An `if` in front of any other model keeps a simple rule as well. Then the rule is in one place and the model in another, and somebody has to remember both.

## On streams, while the world changes

Everybody decides about one row after the other. After each answer they hear what would have been right, and may learn from it. These are the shares of wrong answers, in percent:

| | Nemalite | Random forest | Random patches, River | LightGBM | Network, scikit-learn | Logistic regression |
|---|---|---|---|---|---|---|
| **All fourteen** | **13.7** | 15.2 | 15.5 | 15.8 | 18.1 | 18.6 |
| **The world stays the same** | | | | | | |
| cancer: is the tumor malignant? | 4.6 | 4.7 | 5.4 | 6.9 | **4.4** | 4.7 |
| churn: will the customer leave the bank? | **15.6** | 16.8 | 16.3 | 17.5 | 20.2 | 20.4 |
| credit: will the loan be paid back? | 27.9 | 29.9 | 28.3 | 30.1 | 29.0 | **27.6** |
| diamond: does it cost more than most? | 5.4 | 6.0 | 5.5 | 6.3 | 5.5 | **5.3** |
| house: is it worth over $200,000? | **14.9** | 18.1 | 19.5 | 16.7 | 18.2 | 19.4 |
| income: is it over $50,000? | **16.0** | 18.3 | 17.1 | 18.3 | 20.1 | 18.1 |
| ionosphere: did the radar see something? | 13.4 | **9.1** | 12.3 | 12.0 | 20.5 | 16.2 |
| telephone: will the customer cancel? | **20.6** | 22.6 | 21.4 | 23.8 | 21.0 | 20.8 |
| **In the order in which it happened** | | | | | | |
| bank: will the customer sign? | 11.2 | 10.8 | **9.4** | 12.1 | 11.7 | 10.3 |
| taxi: will they pay by card? | **28.1** | 31.8 | 28.7 | 32.5 | 28.1 | 28.3 |
| **Made up, and the world changes** | | | | | | |
| clouds | **13.0** | 15.3 | 18.4 | 15.7 | 20.7 | 21.1 |
| moons | **4.5** | 7.4 | 6.1 | 8.1 | 20.4 | 20.6 |
| there and back | **2.8** | 7.6 | 8.5 | 8.3 | 10.7 | 10.6 |
| by and by | 14.4 | 13.8 | 19.8 | **12.4** | 23.2 | 36.9 |

Nine methods took part, six of them in two versions, and the table shows the best ones. Nemalite got more right than each of the fifteen on at least nine of the fourteen streams. Where somebody else was best, it was by 0.1 to 2.0 points. Ionosphere is the exception: it has 34 columns and only 351 rows, and that's where trees are clearly better.

**Is it the memory or the network?** Both. We gave a random forest [the same memory](#self-learning-when-the-world-changes). That took it from 15.2% to 14.3%, better than all others here. A network with 16 neurons is still ahead of it, on ten of the fourteen.

**Does it cost something to be ready for change?** Not here. The others have learned from the newest 500 rows in this table, because that's better on average for all of them. If the world stays the same, it's better to learn from everything. Then a random forest gets 14.9% wrong on the first eight streams, LightGBM 15.4% and Nemalite 14.8%. LightGBM is the best one for house and income then, with 13.6% and 15.5%. On the other six streams, that forest gets 18.1% wrong and Nemalite 12.3%.

**What if it finds its own size?** With [`hidden = auto`](#growing) it's 13.7% as well, with networks of three quarters of the size. It takes twice as long.

## The rules

**For the tables:**

- **The rules came first.** They were pushed before anything was measured, and [`bench/README.md`](https://github.com/kamilrybacki/nemalite/tree/main/bench#tables) has all of them, also what had to be fixed on the way. Nemalite wasn't changed because of the results.
- **A rule asks the question**, not somebody who knows the field. Often it's one that nobody would ask, such as who got the Z.
- **One table is out:** constants of physics up to 10⁵⁰, which decision trees, forests, XGBoost and Nemalite all refuse.
- **Everybody gets the same** rows, columns and one CPU core, with two random splits, or three if there are fewer than 1,000 rows. Each table counts once. That they have 313 different subjects is also why the mean says little about yours.
- **Tuned** means 20 settings, tried on a quarter of the rows. Nemalite has no settings to tune. Its masters take longer to learn than a single model does, 4 seconds in the middle, a little longer than tuning a random forest.
- **Labels are marked as measured** (`--by metric`), because they are. Without that there are no masters.
- **Time and size are those of finished programs**, for the 52 tables of the second exam. We turned the models of the others into C and let gcc optimize it, in two ways for trees, and counted the better one. Nemalite is a real `#[nematic_fn]`. The rows come one at a time, in random order. Special compilers for trees may do better.
- **TabPFN plays at home.** Nobody has more rows or columns than it was made for, and it has its most exact setting.
- **Few rows and many, limits and rules** are from the second exam: three random splits of those 52 tables, or ten of the small ones. The first of these is what Nemalite was back then. The last two are what it is now.
- **Who's missing:** newer versions of TabPFN and its relatives, because we couldn't download their weights here.

**For the streams:**

- **These streams were set aside.** Nothing was ever changed because of them. They were measured twice: when nobody had run anything on them before, and again after learning had become three times faster. It was 13.65% the first time and 13.73% the second time, so being faster cost nothing here. The table shows the second time.
- **It was the third time.** After the first two rounds we looked at what went wrong, and improved Nemalite with that. In the second one, a forest with the same memory was clearly better, and one kind of stream had fooled the exam that decides what to forget. So those streams don't count any more. They are among the 31 that Nemalite was improved on.
- **Everybody has default settings.** Nobody gets a law or an eval case. The network of scikit-learn has 16 neurons, like ours. With some tuning for each stream, all of them could do better.
- **The others learn about as often.** River learns from every row. The rest is trained again whenever there is a twentieth more to learn from, and after 100 rows at the latest.
- **Numbers from generators are means of three runs.** The recorded streams have up to 5,000 rows and ran once. Differences of half a point on a single stream mean little.
- **You can repeat it** with [`bench/`](https://github.com/kamilrybacki/nemalite/tree/main/bench).

## What the others don't do

The libraries above don't prove a rule for you. A forest with 99% right answers can still send the one refund that must never go out, and you find out when it does. Here you write that down as a [law](#laws), and until it's proven for every input there are no new weights, however good they are. The same goes for [goals](#goals) and [eval cases](#cli).

It's also one crate instead of a second language, a model server and a pipeline between them. The function is declared in the code that calls it, and if it doesn't fit any more, that code doesn't compile.

## Others with a similar idea

| | What it does | Take it if |
|---|---|---|
| [Program-as-Weights](https://arxiv.org/abs/2607.02512) | Turns a description into a small neural program that runs next to a language model with 0.6 billion weights | the input is text |
| [SmartChoices](https://arxiv.org/abs/2304.13033) | Google's way to put a learned choice into ordinary software, trained from feedback | you want to read how that works in a large company |
| [Vehicle](https://github.com/vehicle-lang/vehicle) | A language for what a network has to fulfil, with a prover behind it and a bridge to Agda | you have a network already, or need to prove more than Nemalite's laws can say |
| [emlearn](https://github.com/emlearn/emlearn) | Turns models from scikit-learn and Keras into C | it's for a microcontroller and never learns there |

## When to take something else

- **Your table is much larger.** Nobody here had more than 10,000 rows to learn from, and mostly it was 1,000. We haven't tried what happens with millions, and boosting is made for them.
- **You know that a straight line does it.** Logistic regression is smaller still, and learns in milliseconds.
- **Your data sits in a table and you live in Python.** A random forest or LightGBM is less work, and one or two points less right is often good enough.
- **You need to know why.** You can read a small decision tree. You can't read this.
- **The input is a text, a picture or a sound.** Ask a [large model](#large-models).
- **You can write the rule down.** Then do that.
- **It has to be mature.** scikit-learn has been in use for well over a decade. This is a proof of concept.

<!-- page: examples | Examples | Functions that return a number or pick one of several options, and compiling ahead of time -->

# Examples

All of these compile and run against the current version.

![Three examples in 44 seconds, with English narration and captions](live.mp4)

The film shows [a pole on a cart](#balance), [handwritten digits](#notebook) and [learning while the program runs](#shadow-mode-let-it-freeze-by-itself). Everything in it was recorded from the examples.

## Return a number

Outputs can have a range too. This function returns seconds.

```rust
{{src/bin/retry.rs#retry}}
```

A number counts as correct if it's off by at most 2.5% of the range, which is 1.5 seconds here. You can change that with `LocalEvalRunner::tolerance`.

## Pick one of several

One flag per option, and the likeliest wins. Laws work here as well.

```rust
{{src/bin/route.rs#route}}
```

## Compile ahead of time

No traffic to learn from yet? `CompilationService` does it all in one go: it gets labels from the teacher, trains, proves and scores. If cases fail, it asks for more labels close to them and starts over, five rounds at most.

The service is async. This example waits for it with a small crate: `cargo add pollster`.

```rust
{{src/bin/ahead.rs}}
```

The labels end up in `.nemalite/labels/`. Run it again and it uses those instead of asking the teacher.

## More in the repository

The [advanced examples](#advanced) are a bit longer.

- [shadow_tuning.rs](https://github.com/kamilrybacki/nemalite/blob/main/examples/shadow_tuning.rs): the full cycle with progress output
- [production.rs](https://github.com/kamilrybacki/nemalite/blob/main/examples/production.rs): the frozen build, with timing
- [live_learning.rs](https://github.com/kamilrybacki/nemalite/blob/main/examples/live_learning.rs): learns nonstop and swaps in better weights by itself, see [shadow mode](#shadow-mode-watch-it-learn)
- [llm_teacher.rs](https://github.com/kamilrybacki/nemalite/blob/main/examples/llm_teacher.rs): a language model as teacher, listing the cases it disagrees on

<!-- page: advanced | Advanced examples | Answers with an "unsure", short texts, existing decisions as labels, a web service, CI, WebAssembly, Python -->

# Advanced examples

However a network was trained or checked, the rest of your code only sees a function. That's why most of these examples start with the call.

The numbers on this page were measured with the code you see. The complete programs are in [docs/source/example](https://github.com/kamilrybacki/nemalite/tree/main/docs/source/example).

Looking for several functions in one program? See [Reading receipts](#receipts).

## Ask the model only when unsure

```rust
{{src/bin/cascade.rs#cascade_call}}
```

A function that returns `bool` has to guess when a ticket is close to the boundary. Give it a third answer and it can pass those tickets on.

```rust
{{src/cascade.rs#cascade}}
```

An eval case passes if the probability is on the right side of 0.5, so nothing changes for the suite. This is what a million random tickets look like after training on 500 labels:

| Output | Wrong answers | Asks the model |
|---|---|---|
| `bool` | 0.87% | never |
| `Answer` | none | for 8.4% of tickets |

The model in this test was a stand-in that is always right. A real one adds mistakes of its own.

## Read short texts

```rust
{{src/bin/spam.rs#spam_call}}
```

Text has to become numbers first. This function gives every word one of 512 slots.

```rust
{{src/bin/spam.rs#fingerprint}}
```

You don't need a teacher if people have already made the decisions. The [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) has 5,574 text messages, each marked as spam or not. They go into a `LabelSet`, the network is built from that, and the next build of your program embeds it.

```rust
{{src/bin/spam.rs#spam}}
```

Training takes less than 40 ms on a 2-core cloud machine and gives 16.5 KB of weights. Over five random splits, 97.6% to 98.0% of the unseen messages were judged correctly. In the first split, 16 of 162 spam messages got through and 10 of 952 normal ones were blocked.

## Learn in staging, freeze in production

```sh
curl localhost:3000/triage -H 'content-type: application/json' \
  -d '{"error_rate": 60, "affected_users": 500,
       "mentions_outage": false, "is_billing": false}'
# true
```

Both use the same handler. Staging is built with the `tune` feature and learns from every request. Production contains the frozen weights and no training code.

```rust
{{src/bin/serve.rs#serve}}
```

```sh
cargo run --release --bin serve --features serve,tune   # staging
curl -X POST localhost:3000/freeze                      # once it has seen enough
cargo run --release --bin serve --features serve        # production
```

Freeze too early and you get a `409`. After a single ticket it said `not ready: 1 of 6 eval cases fail`.

`Ticket` also needs `#[derive(serde::Deserialize)]`. Keep `/freeze` away from the public internet, since anyone who reaches it can change the weights.

## Catch stale weights in CI

The same labels always give the same weights, so CI can train again and compare:

```sh
cargo nemalite check
```

It fails if someone edits a label without freezing again, or adds a law or an eval case that the weights don't satisfy. The labels have to be recorded for this. The [command line](#cli) and `CompilationService` do that by default.

## Run it in a browser

```js
urgent(60, 500, false, false); // 1, so it's urgent
```

A frozen function needs no threads, files or clock, so it compiles to WebAssembly without changes. Put it behind a small library:

```toml
{{../web/Cargo.toml#web}}
```

```rust
{{../web/src/lib.rs}}
```

```sh
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown
```

```js
const file = await fetch("triage_web.wasm");
const { instance } = await WebAssembly.instantiate(await file.arrayBuffer());
const { urgent } = instance.exports;
```

The file is 1.7 KB, weights included. The [playground](#playground) brings the trainer and the prover along and takes 233 KB.

## Call it from Python

```python
{{../web/triage.py#python}}
```

This is the library from the last section, built for your own machine:

```sh
cargo build --release
```

Linux needs the `.so` file, macOS the `.dylib` and Windows the `.dll`. A call takes about 0.9 µs from Python 3.13. Nearly all of that is `ctypes`, because the function itself needs nanoseconds.

<!-- page: notebook | A notebook | Reading handwritten digits in a Jupyter notebook, in Rust: training, mistakes, and saying "not sure" -->

# A notebook

You can try things out in Jupyter before you put them in a program. [digits.ipynb](https://github.com/kamilrybacki/nemalite/blob/main/examples/notebooks/digits.ipynb) teaches a network to read handwritten digits. GitHub shows it with all results, and this page has the main parts.

![Twenty handwritten digits, 8 by 8 pixels each]({{digits.ipynb#draw:image}})

The images come from [E. Alpaydin and C. Kaynak](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).

## Set it up

Install [Jupyter](https://jupyter.org/install) and a kernel for Rust. The kernel takes some minutes to compile.

```sh
cargo install evcxr_jupyter && evcxr_jupyter --install
git clone https://github.com/kamilrybacki/nemalite
jupyter lab nemalite/examples/notebooks/digits.ipynb
```

The first cell loads Nemalite:

```rust
{{digits.ipynb#setup}}
```

## Declare the function

An image is 64 numbers and the answer is one of ten digits. The eval suite has a typical example of each, and weights that misread any of them are refused.

```rust
{{digits.ipynb#declare}}
```

## Train it

The images are already labelled, so there's no teacher. This trains on 1,427 of them and tries the last 360:

```text
{{digits.ipynb#train:text}}
```

With fewer labels, the eval suite does its job:

```text
{{digits.ipynb#curve:text}}
```

A simpler method does better here. If you look for the most similar of the known images, you get 95.6% right. But you have to keep all of them around, and the network fits into 10 KB.

## Look at the mistakes

This is where a notebook helps. First the right answer, then what the network read:

![The 31 digits the network misread. Eight of them are a 1 with a long hook]({{digits.ipynb#mistakes:image}})

Many are a 1 with a long hook, which looks like a 9 to the network. More examples of those would help.

## Let it say "not sure"

```rust
{{digits.ipynb#sure}}
```

```text
{{digits.ipynb#sure:text}}
```

So 5 mistakes are left instead of 31, and 97 images go to a person.

<!-- page: balance | A slow algorithm | A network learns from a planner that looks ahead and does its job about 900 times faster -->

# A slow algorithm

Sometimes you already have code that gives the right answer, but it's too slow to run every time. Then it can be the teacher.

[examples/balance](https://github.com/kamilrybacki/nemalite/tree/main/examples/balance) keeps a pole upright on a cart whose motor only knows full left and full right. Shove it, and change who decides:

<!-- live: pole -->

This draws it in your terminal and shoves the pole every two seconds:

```sh
cargo run --release -p balance
```

## The slow way

Try all 1024 ways to push during the next 0.8 seconds and take the best. Then do it again, 50 times a second.

```rust
{{../../../examples/balance/src/planner.rs#planner}}
```

## The fast way

```rust
{{../../../examples/balance/src/lib.rs#declaration}}
```

The laws cover the moment when a mistake costs most: when the pole leans far and keeps falling, the cart always goes the way it falls.

```rust
{{../../../examples/balance/src/lib.rs#laws}}
```

The network learned from 3,607 decisions of the planner and takes up 436 bytes.

## How well it balances

Each number is the share of 100 poles that stay up for a minute while someone shoves them every two seconds. Shoves are in degrees per second.

| Decided by | Up to 40 | Up to 60 | Up to 80 | Time per decision |
|---|---|---|---|---|
| Where the pole leans | 0% | 0% | 0% | 1 ns |
| Weighted sum of all four numbers | 100% | 95% | 34% | 2 ns |
| Planner | 100% | 100% | 84% | 27 µs |
| **Network** | 100% | 99% | 71% | 14 ns |

The weights of the sum were fitted to the same decisions. If the shoves are gentle, use that. The network pays off when they aren't and the planner is too slow.

## Leave out what can't be saved

Some poles fall whatever you do. The planner still answers, but the answer means nothing. With those labels in the training data, one of the laws couldn't be proven. Without them it worked at the first attempt.

<!-- page: receipts | Reading receipts | A whole program with four nematic functions, trained and measured on public data -->

# Reading receipts

[examples/receipts](https://github.com/kamilrybacki/nemalite/tree/main/examples/receipts) turns the text of a scanned receipt into a record: shop, address, date and total. Four nematic functions take the decisions that are hard to write down. Together they take up 2528 bytes.

```sh
git clone https://github.com/kamilrybacki/nemalite && cd nemalite
cargo run --release -p receipts -- examples/receipts/samples/*.csv
```

```text
examples/receipts/samples/needle.csv
  shop     NEEDLE AND THREAD SDN BHD
  address  NO. 12, JALAN BENANG 3, TAMAN CONTOH, 40000 SHAH ALAM, SELANGOR
  date     2026-03-14
  total    150.00
  ok
```

This receipt is made up. The networks learned from real ones.

## Who decides what

| Step | Decided by | Bytes |
|---|---|---|
| Find rows, dates and amounts | ordinary code | |
| Is this the name of the shop? | `names_the_shop` | 660 |
| Does this belong to its address? | `part_of_address` | 356 |
| Was this amount paid in the end? | `looks_like_total` | 1332 |
| Should a person check the result? | `needs_a_look` | 180 |

## One of the four

A receipt is full of amounts: prices, a subtotal, tax, cash, change. Rows say "total" in too many ways to list them, so a network decides:

```rust
{{../../../examples/receipts/src/decisions.rs#total}}
```

It sees 18 numbers and flags about an amount, such as its position on the page and whether the row mentions tax. The program scores every amount and takes the best one:

```rust
{{../../../examples/receipts/src/reader.rs#choose}}
```

## A function that watches the others

`needs_a_look` sees how sure the other functions were, and whether the simplest rule comes to the same total. A missing date or total needs no network to notice:

```rust
{{../../../examples/receipts/src/reader.rs#read}}
```

It has to learn from mistakes on shops that are new to the other functions. So those were trained five times, each time without a fifth of the shops, and read the receipts that were left out.

## How well it reads

People wrote down the answers for the 626 receipts of the [SROIE](https://arxiv.org/abs/2103.10213) dataset. 488 were used for learning. The other 138 come from 46 shops that the networks have never seen:

| | Simple rule | Program | Every shop counted once |
|---|---|---|---|
| Total | 92 (last row that says "total") | 134 | 96% |
| Name of the shop | 113 (first row) | 126 | 79% |
| Date | | 138 (ordinary code) | 100% |
| All three | | 123 | |

One shop has 42 of those receipts, which is why the last column is there.

`needs_a_look` sends 22 of the 138 to a person. Of the 116 it lets through, 108 are right, so eight mistakes get past it. That's too many for bookkeeping without anybody looking.

## What we learned

- **Look at the labels first.** "KILN SDN BHD (139386 X)" was marked as not being a name, because the answers leave out the registration number. Fixing that helped the name of the shop more than anything else.
- **What you can write down stays code.** Dates have known formats, and all 138 were right without a network.
- **Smaller was better.** With eight hidden units instead of two, `needs_a_look` let 26 mistakes through instead of 17 on the receipts used to choose its size.

## Train it yourself

```sh
examples/receipts/teach.sh
```

It downloads the receipts, labels, trains, proves and measures in about three minutes. The receipts aren't in the repository, because real people's names are on them. The recorded labels only contain what the networks see.

<!-- page: science | Atoms and concrete | Two small programs from physics and engineering, compared with the rules people use -->

# Atoms and concrete

Two small programs, one from physics and one from engineering. Both compare the network with rules that people already use.

## Physics: when does a crystal melt?

[examples/melting](https://github.com/kamilrybacki/nemalite/tree/main/examples/melting) simulates 500 atoms and heats them. For every atom, a network of 308 bytes says whether it still belongs to the crystal. This box has 256 of them, seen from the front:

<!-- live: crystal -->

The whole example runs in a terminal:

```sh
cargo run --release -p melting
```

```text
temperature  atoms in the crystal
       0.80  #########################################          82%
       0.96  ######################################             77%
       1.12  ################################                   64%
       1.28  ######################                             45%
       1.44  ##################                                 36%
       1.60  #####                                              11%
       1.76  ##                                                 4%
```

Atoms in a warm crystal jitter so much that their surroundings look a lot like a liquid. The network sees six numbers about the nearest neighbours:

```rust
{{../../../examples/melting/src/order.rs#declaration}}
```

It learned from simulated crystals and liquids of the same density and temperature. These are new simulations at four other temperatures. Every simple rule is a threshold on one number, chosen on the same data:

| Decided by | 0.65 | 0.75 | 0.90 | 1.05 |
|---|---|---|---|---|
| Number of close neighbours | 57.5% | 55.9% | 54.8% | 52.1% |
| Gap after the twelfth neighbour | 71.5% | 69.0% | 63.6% | 61.9% |
| Odd angles | 88.0% | 85.3% | 80.8% | 77.4% |
| Opposite neighbours | 89.6% | 86.0% | 82.2% | 77.7% |
| **Network** | **90.8%** | **89.2%** | **85.4%** | **81.6%** |

## Engineering: is the concrete strong enough?

[examples/concrete](https://github.com/kamilrybacki/nemalite/tree/main/examples/concrete) tells from the mix and the age whether concrete has reached 30 MPa. The network takes up 212 bytes and learned from laboratory tests published by [I-Cheng Yeh](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).

```sh
cargo run --release -p concrete
```

```text
days  ordinary mix      rich mix
    3  0.01 Weak         0.15 TestIt
    7  0.02 Weak         0.73 TestIt
   14  0.04 Weak         0.97 Strong
   28  0.13 TestIt       1.00 Strong
   90  0.76 TestIt       1.00 Strong
```

It has three answers. If the network isn't sure, somebody should crush a sample:

```rust
{{../../../examples/concrete/src/mix.rs#advice}}
```

On 308 tests of mixes it hadn't seen, compared with a formula from 1918 that was fitted to the same data:

| Decided by | Right, of 308 | Weak called strong | Strong called weak |
|---|---|---|---|
| "Wait 28 days" | 229 | 55 | 24 |
| Abrams' law, fitted | 266 | 15 | 27 |
| **Network** | **280** | 15 | 13 |

Where the network is sure, it's right on 200 of 207. It's still an example, not a way to decide when to remove formwork.

## Where it didn't help

We also tried the jet engines that NASA [simulated](https://github.com/hankroark/Turbofan-Engine-Degradation) for research on maintenance (FD001). The question was whether an engine fails within 30 flights. A threshold on a single pressure sensor, chosen on the training data, was right for 90 of 100 engines. Small networks were right for 89 to 91. So there's no example with jet engines.

<!-- page: agents | Coding agents | Skills for coding agents and how to install them -->

# Coding agents

Nemalite suits coding agents, because every step is a command that says what went wrong and what to do next. The repository comes with skills that teach an agent the rest.

## Install the skills

In Claude Code:

```text
/plugin install nemalite --marketplace kamilrybacki/nemalite
```

In Codex, Cursor and other agents that read `SKILL.md` files:

```sh
npx skills add kamilrybacki/nemalite
```

| Skill | What it does |
|---|---|
| `nemalite` | adds or changes a nematic function, from the declaration to the commit |
| `nemalite-candidates` | looks for decisions in your code that a network could take over, and says so if there are none |
| `nemalite-review` | reviews changes to functions, labels and weights |

## Ask for it

- "decisions.csv has what our operators decided. Replace the model call in alerting.rs with a nematic function."
- "Where in this repository would Nemalite save us model calls?"
- "Review the Nemalite changes on this branch."

## What the skills insist on

- Eval cases and laws stay as they are, even if a function doesn't pass. The agent reports the failing case instead.
- Labels come from real decisions if there are any. If the agent labels inputs itself, it has to tell you.
- A rule that fits into a few lines stays code.
- Networks don't decide about people's money, health, access or jobs.

## How well it works

CI runs the steps of the `nemalite` skill in an empty project. The repository also has three [test cases](https://github.com/kamilrybacki/nemalite/tree/main/plugins/nemalite/evals) for agents. On 25 December 2026, a Claude agent went through each of them once:

| Task | What the agent did |
|---|---|
| Replace a model call, given 420 decisions by operators | trained on the first three weeks, then differed from the operators in 1 of the 105 decisions of the last week |
| Summarise incident reports and name the culprit | declined to use a network for it, and gave the reasons |
| Review a pull request that weakens a function | found the dropped law and the changed eval case |

The decisions in the first task are made up. The pull request in the third has been rewritten since, because its weights didn't belong to its code. One run each doesn't tell you how reliable an agent is. With `claude plugin eval` you can repeat them with yours.

## Read the documentation as Markdown

[llms.txt](llms.txt) lists every page of this website as a Markdown file, and [llms-full.txt](llms-full.txt) has all of them in one.

## Tell agents about your functions

If your repository has an `AGENTS.md` or `CLAUDE.md`, add this:

```md
Functions with `#[nematic_fn]` are small neural networks.

- Run `cargo nemalite status` before you change one.
- Run `cargo nemalite check` afterwards.
- Don't edit `.nemalite/artifacts/` or `nemalite.lock` by hand.
- Don't remove eval cases or laws to make a function pass.
```

<!-- page: reference | Reference | The attribute, feature types, generated functions, errors, Cargo features and files -->

# Reference

## The attribute

| Argument | Required | Example |
|---|---|---|
| `behavior` | yes | `"Is this ticket urgent?"` |
| `eval_suite` | yes | `[outages, billing]` |
| `always` | no | `[never_for_billing]` |
| `goals` | no | `[few_overlooked, little_trouble]`, see [goals](#goals) |
| `hidden` | no, default 16 | `32`, or `auto` to let the network [find its size](#growing) |
| `sealed` | no | no value, [encrypts](#sealed) weights and labels |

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
| `f::decide(input)` | [`Decision<Output>`](#feedback) | with `feedback` or `online-tuning` |
| `f::explore(input, share)` | the same, sometimes with the other answer | the same, if the function returns `bool` |
| `f::recall(text)` | `Result<Decision<Output>, RecallError>` | with `feedback` or `online-tuning` |
| `f::unlock()` | `Result<(), SealError>` | if the function is [sealed](#sealed) |

## FreezeError

| Variant | When |
|---|---|
| `NotStarted` | there are no labels yet |
| `NotReady` | eval cases fail, a law can't be proven or a [goal](#goals) isn't reached |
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
| both | `sealed` | [sealed functions](#sealed) |
| `compiler` | `online-tuning` | `compiler::install` |
| `compiler` | `cli` | `compiler::cli::run`, the [command line](#cli) |
| `compiler` | `openai` | `OpenAiTeacher` |

## Files

| Path | Contents |
|---|---|
| `.nemalite/artifacts/<hash>.bin` | weights: a 48-byte header plus 4 bytes per parameter |
| `.nemalite/labels/<hash>.csv` | labels, if you record them. The columns `by` and `weight` appear once there is [feedback](#feedback), and `from` once a label [says where it's from](#goals-labels-that-belong-together) |
| `.nemalite/*/<hash>.sealed` | the same two for a [sealed](#sealed) function, encrypted |
| `.nemalite/proofs/<hash>.lean` | [Lean proofs](#lean), if you save them |
| `.nemalite/decisions/` | what a [learning program](#self-learning) was told, ignored by Git |
| `nemalite.lock` | which weights each function uses, and what became of its goals |
| `.nemalite/live/<hash>.csv` | scores for `watch`, ignored by Git |

Commit all of them but those that Git ignores. They live next to the `Cargo.toml` of the crate that declares the function.

<!-- page: limits | Limits | What Nemalite is not good at -->

# Limits

Nemalite is a proof of concept. You're most likely to run into these.

**Text needs preparation.** Features are numbers and flags. For short texts you can [hash the words](#advanced-read-short-texts). Anything longer needs an embedding.

**Editing a suite or a law doesn't invalidate weights.** Nemalite only tracks their names. Add the unit test from the [quickstart](#quickstart) or [rebuild the weights in CI](#advanced-catch-stale-weights-in-ci) and you'll notice.

**A small suite is easy to pass.** The network on the start page passes all six cases after 40 tickets and still gets 5% of random ones wrong. Add cases close to your thresholds, where it's most likely to slip.

**The network in shadow mode forgets.** It practises on the latest 4,096 inputs. If one kind stops coming in, it gets worse at that kind. Frozen weights don't have this problem as long as your eval cases cover it. See [shadow mode](#shadow-mode-watch-it-learn).

**Learning from facts takes a moment.** The [masters](#how-it-works-when-the-labels-are-facts) need seconds, and with goals about half a minute for 3,000 facts. `cargo nemalite check` learns again and takes just as long. A program that learns while it runs does without them, and knows less than it could.

**Labels are only as good as the description.** One language model has been measured, and it was perfect where the description says exactly where the line is. Where it doesn't, [its answers changed](#feedback-a-language-model-as-judge) with what it was told. The judge in the comparison of [feedback](#feedback-why-a-few-answers-are-enough) is made up.

**Declarations need module level.** `#[nematic_fn]` doesn't work inside another function.

**It's not on crates.io.** The `nemalite` crate there is an unrelated project, so use the Git dependency.

## License

[MIT](https://github.com/kamilrybacki/nemalite/blob/main/LICENSE).
