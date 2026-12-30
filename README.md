# Nemalite

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.svg">
  <img src="docs/images/banner-light.svg" alt="Describe a function in plain words. Ship it as 436 bytes." width="100%">
</picture>

<sub>Each thread is a support ticket. It lines up once the network answers it correctly, as recorded in a real training run. There are 302, as many as the worm *C. elegans* has neurons. One still swims at the end: its ticket is right at the limit, and the network gets it wrong.</sub>

[![CI](https://github.com/kamilrybacki/nemalite/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kamilrybacki/nemalite/actions/workflows/ci.yml)

**[Start with a worm](https://kamilrybacki.github.io/nemalite/#worm)** |
[Quickstart](https://kamilrybacki.github.io/nemalite/#quickstart) |
[Playground](https://kamilrybacki.github.io/nemalite/#playground) |
[Command line](https://kamilrybacki.github.io/nemalite/#cli) |
[Examples](https://kamilrybacki.github.io/nemalite/#examples) |
[Limits](https://kamilrybacki.github.io/nemalite/#limits)

Nemalite is a Rust library for decisions that are too fuzzy for an `if` and too frequent for a language
model. You describe a function and give it a few test cases. Nemalite trains a tiny neural network to match,
proves the rules you set, and compiles the weights into your binary.

```rust
#[nematic_fn(
    behavior = "Determines whether a support ticket is an urgent outage. \
                Billing tickets are never urgent. Any other ticket is urgent \
                if more than 40% of requests fail, or if it mentions an \
                outage and affects more than 2500 users.",
    eval_suite = [outages, billing],
    always = [never_for_billing]
)]
pub fn is_urgent(ticket: Ticket) -> bool;

fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}
```

To the rest of your code it's a function like any other:

```rust
if is_urgent(ticket) {
    page_someone(ticket);
}
```

## It learns by itself

One line, and the function learns from what becomes of its decisions. It can start out knowing nothing, and it
remembers after a restart:

```rust
compiler::learn_in("state")?;

let decision = is_urgent::decide(ticket);
if decision.answer {
    page_someone(ticket);
}
// Later, when somebody knows.
decision.should_have_been(true);
```

New weights only take over if they pass every eval case and keep every law, proven again each time. When the world
changes, it lets go of what no longer holds.
[Three steps to a program that learns](https://kamilrybacki.github.io/nemalite/#self-learning)

## Like a worm, then like a nematic

A worm with 302 neurons finds food with one small decision: go on or turn around. It has three things that a nematic
function has as well.

- **It steers.** A few senses go in, one decision comes out.
- **It learns.** After it has found food in salt it looks for salt, after it has starved in salt it stays away. Same
  worm, other experience.
- **It has reflexes.** A touch at the nose turns it around, whatever it has learned. Here, that is a proven law.

<a href="https://kamilrybacki.github.io/nemalite/#worm"><img src="docs/images/worm.svg" alt="Two worms on the same plate for an hour. The one that has found food in salt before crawls to the salt and stays there. The one that has starved in salt leaves it and crawls everywhere else." width="100%"></a>

What it has learned, a worm forgets. A nematic, the liquid in your display, can line up and stay that way without power.
So does a function once it's frozen: it's a few hundred bytes in your repository, and nothing moves them.

## Why not one large network

Because a small one can do what a large one can't: it can be proven for every input, it answers in nanoseconds, and it
learns one thing without touching the rest. It's a reflex, not a brain, and it works best next to one: it decides
whether a language model is asked, what it gets to read and when to step in.
[More about that, with numbers](https://kamilrybacki.github.io/nemalite/#large-models)

## What you get

- **Small and fast.** The weights of this function take up 436 bytes, and a call takes about 10 nanoseconds. By
  default the library has no runtime dependencies. There is no model server to run.
- **Rules that always hold.** A law is proven for every possible input before the function can ship.
  [Lean](https://kamilrybacki.github.io/nemalite/#lean) can check that proof a second time.
- **Goals of your own.** Say that at most 1% may be missed, or that a miss is ten times as bad as a false alarm, and
  the network is [trained for that](https://kamilrybacki.github.io/nemalite/#goals).
- **It learns from what became of it.** Tell it what was right, what a decision cost, or let a language model
  judge. A hundred reviewed decisions can [outweigh a thousand outdated labels](https://kamilrybacki.github.io/nemalite/#feedback).
- **More often right than much bigger models.** On 52 public tables that nobody had looked at, it was wrong for 15.8%.
  The best of 13 others, LightGBM with tuned settings, was wrong for 16.5%, and every kind of boosting is larger and
  slower. With TabPFN, a network of 103 MB, it's a draw. On fourteen streams of decisions, where the world may change,
  it was 13.7%, a random forest 15.2% and LightGBM 15.8%.
  [Compared with others](https://kamilrybacki.github.io/nemalite/#compared), also where they win.
- **Weights you can trace.** The same labels give the same bytes on Linux, macOS, Windows and in WebAssembly,
  so CI can train again and compare.
- **Errors while you build.** If weights are missing, damaged or out of date, the code doesn't compile, and the
  message says what to do.

> [!NOTE]
> This is a proof of concept, and it isn't on crates.io. It was called Kintsugi until December 2026.

## Try it

The [playground](https://kamilrybacki.github.io/nemalite/#playground) runs the library in your browser. Measure
water at any temperature and pressure, and watch a network work out where it freezes and boils. Next to it are
[more figures that move](https://kamilrybacki.github.io/nemalite/#figures): shove a pole that a network keeps upright,
heat a crystal until it melts, and teach a network the signs that you draw.

Or on your machine:

```sh
git clone https://github.com/kamilrybacki/nemalite && cd nemalite

# Answers tickets, learns from them at the same time, then freezes the weights
cargo run --release --example shadow_tuning --features online-tuning

# Learns for half a minute and swaps in better weights by itself. Add `-- watch` in a second
# terminal to see it live
cargo run --release --example live_learning --features cli

# Starts with a single neuron and grows while the program runs
cargo run --release --example growing --features online-tuning

# Starts out knowing nothing and learns from what it's told. Run it twice, it remembers
cargo run --release --example self_learning --features online-tuning

# Is told how its decisions went, and corrects a description that has become wrong
cargo run --release --example feedback --features online-tuning

# The same function in a build without any training code
cargo run --release --example production --features frozen
```

[`examples/worm`](examples/worm) is the worm from above, `cargo run --release -p worm` draws it in your terminal.

[`examples/receipts`](examples/receipts) is a larger program. Four functions with 2528 bytes of weights read scanned
receipts, trained and measured on public data. [Read how it works](https://kamilrybacki.github.io/nemalite/#receipts).
Smaller ones watch a [crystal melt](examples/melting), tell whether [concrete](examples/concrete) is strong enough and
[balance a pole](examples/balance) 900 times faster than the algorithm they learned from. There's also a
[notebook](examples/notebooks/digits.ipynb) that reads handwritten digits.

## Use it in your project

The [quickstart](https://kamilrybacki.github.io/nemalite/#quickstart) starts from an empty project. Once
`cargo nemalite` is [set up](https://kamilrybacki.github.io/nemalite/#cli), it takes you from the declaration
to the commit:

```sh
cargo nemalite sample is_urgent > sample.csv   # inputs that need an answer
cargo nemalite label is_urgent sample.csv      # record the answers
cargo nemalite freeze is_urgent                # train, prove and store
cargo nemalite check                           # for CI: does everything still fit together?
```

The answers can come from people, from decisions you already have, or from a
[language model](https://kamilrybacki.github.io/nemalite/#teachers) behind any server that speaks OpenAI's chat
API. In [shadow mode](https://kamilrybacki.github.io/nemalite/#shadow-mode) a function learns from live traffic
instead, and `cargo nemalite watch` draws how that is going.

## How it works

```mermaid
flowchart LR
    spec["Description,<br>eval cases, laws"] --> label["Label inputs"]
    label --> train["Train"]
    train --> gate{"Every case passes?<br>Every law proven?"}
    gate -- "no, label more" --> label
    gate -- yes --> seams["Weights<br>in .seams/"]
    seams --> binary["Function<br>in your binary"]
    classDef kept stroke:#b88a1e,stroke-width:3px
    class seams kept
```

Eval cases only score the network, it's never trained on them. If one fails or a law can't be proven, nothing is
stored. Training code only exists in builds that ask for it with a Cargo feature.

You don't have to guess how big a network should be. With `hidden = auto` it
[evolves](https://kamilrybacki.github.io/nemalite/#growing): neurons and layers come and go, and the smallest
network that isn't measurably worse than the best one is what you get.

## Does it fit?

| Good fit | Better without it |
|---|---|
| A handful of numbers and flags as input | Long texts and images |
| Asking a language model the same kind of question thousands of times | A rule that fits into a few lines. Write it as code |
| Past decisions to learn from, or someone who can label a few hundred inputs | Decisions about people's money, health, access or jobs |

## Coding agents

There are skills that teach an agent to add, find and review nematic functions. In Claude Code:

```text
/plugin install nemalite --marketplace kamilrybacki/nemalite
```

In Codex, Cursor and others:

```sh
npx skills add kamilrybacki/nemalite
```

Agents can also read the documentation [as Markdown](https://kamilrybacki.github.io/nemalite/llms.txt).

## Contributing

| Path | What it is |
|---|---|
| [`lib/`](lib) | the crate `nemalite`, the only part that ends up in production |
| [`macros/`](macros) | `#[nematic_fn]` |
| [`compiler/`](compiler) | training, proofs, teachers and the command line |
| [`docs/source/`](docs/source) | everything the website is made of |
| [`plugins/`](plugins/nemalite) | the skills for coding agents |

[AGENTS.md](AGENTS.md) has the checks to run and what must not change. It's written for people, too.

## The name

*Nema* is Greek for thread. It is in *nematode*, the worm that looks like one, and in *nematic*, the liquid crystal whose
molecules line up like threads. Nemalite is a mineral that grows in threads. A function here has something of all three: it's
as small as the nerves of a worm, it lines up while it learns, and in the end it's solid. The weights live in `.seams/`,
because a seam is what a thread leaves behind.

## License

[MIT](LICENSE). Contributions you submit are licensed the same way.
