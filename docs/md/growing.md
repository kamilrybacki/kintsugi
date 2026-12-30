# Growing networks

A network has one hidden layer with 16 neurons unless you say something else. If you'd rather not guess, say `auto`:

```rust
#[nematic_fn(
    behavior = "True if a room feels comfortable to somebody dressed for the season. Too warm, too \
                cold, too dry and too damp all make it false.",
    eval_suite = [obvious],
    hidden = auto
)]
fn is_comfortable(room: Room) -> bool;
```

The network now finds its own size. Everything else stays as it is: the same commands, the same files, the same calls. Functions without `auto` keep their size and their weights.

## How it finds its size

`freeze` lets networks evolve:

1. It starts with five networks. They have 1, 2, 4, 8 and 16 neurons.
2. Every generation brings up to eight new ones. Most descend from one that did well and differ from it in one thing: a few more neurons, a neuron split in two, a new layer, a few neurons fewer, or just more practice. Some have two parents side by side in one body, and one in ten starts from nothing.
3. Children keep what their parents know. Nobody listens to a new neuron yet, and a new layer only passes on what it gets. So a child that has grown first answers exactly like its parent, and training decides what becomes of the new part.
4. Everybody learns from four fifths of the labels and is graded on the rest. If there are fewer than 5,000 labels, that happens up to five times with other labels in the exam. Otherwise luck would pick the winner.
5. A network survives as long as no other one is both smaller and better.
6. [Laws](laws.md) take part from the beginning. In every generation the best candidate is searched for inputs that break one, and everybody has to learn from what turns up.
7. After five generations without a better network, neurons are only taken away.

The smallest network that isn't measurably worse than the best one then learns from all labels. If that leaves two or three neurons of a wide layer outside of a [group of four](how-it-works.md#why-a-call-is-so-fast), it gets one or two more first, because ten neurons can take longer than twelve. It has to keep every law and pass every eval case, like any other network. If it can't, the next bigger ones get a try.

There are never more than three hidden layers with 64 neurons each. The search is as [reproducible](how-it-works.md#same-labels-same-bytes) as the rest: the same labels give the same family tree and the same bytes.

`freeze` tells you how it went. This is a function from the [receipts](receipts.md) example, which had 16 neurons before:

```text
receipts::decisions::looks_like_total: frozen
  372 bytes, 5480 labels, 4 of 4 eval cases pass, 0 of 0 laws proven
  its shape is 18 → 4 → 1
  found it in 12 generations with 93 networks: 18 → 16 → 1, 18 → 8 → 1, 18 → 5 → 1, 18 → 4 → 1
```

## From facts

If the labels are [facts](how-it-works.md#when-the-labels-are-facts), nothing evolves. The masters know the answers to as many inputs as anybody wants, so it's quick to see how much of that a network of some size has understood. The first four of these have a try. If the largest one is the only one that has understood enough, or if none of them has, the next one has its turn, too. The smallest one that has understood about as much as any of the others ships:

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

If there are [laws](laws.md), a network of any of these sizes [has room for them](laws.md#a-law-that-is-built-in).

**If your labels are recorded outcomes, use `hidden = auto`.** On the [public tables](compared.md) that's 16.6% wrong in place of 18.1% with 16 neurons. And only `auto` has room for laws.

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

In [shadow mode](shadow-mode.md), a network with `hidden = auto` starts with a single neuron and grows while it answers.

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

A [program that learns](self-learning.md) from what becomes of its decisions evolves in another way, because every decision may change what it should be. It starts with 16 neurons. Whenever there is half as much more to learn from, or after the world has changed, it tries a few mutations: twice or half as wide, a layer more or less, more or less careful with single facts, and looking at fewer or more of the inputs. Each is judged by facts that it hasn't seen. A bigger network has to get more of them right, a smaller one only has to be about as good.

There are at most three layers with 32 neurons each. On the [streams](compared.md) that nobody had seen before, such networks were as often right as those with 16 neurons, 86.3%, with three quarters of the size and in twice the time. Two spirals wound around each other are hard for a single layer: there, 16 neurons got 6.6% wrong, and those that could grow 2.5%.

## What it costs

**Time.** For the seven functions, `freeze` took 0.3 to 1.7 seconds on a 2-core cloud machine. With 16 neurons and no search it's a fraction of that. `cargo nemalite check` builds the weights again and takes just as long. Nothing changes for a build that only embeds them.

**Speed, if it goes deep.** More layers take longer to compute. For the [pole](balance.md), a shape of 4 → 3 → 5 → 6 → 1 takes 32 ns per decision, and one layer with 16 neurons 9 ns.

**Lean.** [Lean proofs](lean.md) only cover networks with one hidden layer and without pieces so far. Nemalite's own proofs cover all of them.

**It trusts your labels.** The pole shows what that means. Its labels come from a few long runs, so the exam asks about situations that are much like those in the lessons. Of 30 networks that found their own size, the average one kept the pole up for 99.3% of the runs with shoves of 60°/s, and with 16 neurons it was 99.5%. At 80°/s it was 62% against 66%. If what counts happens after the answer, test for that and set the size yourself.

**It doesn't know where labels come from.** [Splicedock](https://github.com/kamilrybacki/splicedock) has a network that marks passages which give orders to a language model. What counts there is whether it recognizes attacks by an author it knows nothing of. With two neurons, a size that was chosen by hand, it marks 60% of them, averaged over ten collections of attacks that were left out one author at a time. Networks that found their own size mark 49% and are eight times bigger, because each of their exams has attacks by the same authors as the lessons. If your labels come from a few sources and new sources are what you care about, leave whole sources out when you test, and set the size yourself.
