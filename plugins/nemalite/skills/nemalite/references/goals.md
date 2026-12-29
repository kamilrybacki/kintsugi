<!-- Generated from docs/source/content.md, see https://kamilrybacki.github.io/nemalite/#goals -->

# Goals

Without anything else, a network makes as few mistakes as it can, and all mistakes are equal. Often they aren't. Overlooking an outage is worse than a false alarm, and an outage with 9,000 users is worse than one with 20.

A goal is a metric and what should become of it. You list goals next to the laws:

```rust
#[nematic_fn(
    behavior = "Is this ticket an urgent outage?",
    eval_suite = [clear_cases],
    always = [never_for_billing],
    goals = [few_overlooked, little_trouble]
)]
fn is_urgent(ticket: Ticket) -> bool;

/// Of all people hit by an urgent outage, we overlook at most one in a hundred.
fn few_overlooked() -> Goal<bool> {
    misses().weighted_by("affected_users").at_most(0.01)
}

/// Apart from that, we wake up as few people for nothing as possible.
fn little_trouble() -> Goal<bool> {
    mean(minutes_lost).minimize()
}

fn minutes_lost(ticket: FeatureRow<'_>, urgent: bool, answer: bool) -> f32 {
    match (urgent, answer) {
        // It takes longer to find out if the ticket says that there is an outage.
        (false, true) if ticket.flag("mentions_outage") => 30.0,
        (false, true) => 10.0,
        _ => 0.0,
    }
}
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
| `bytes()` | the size of the weights, for networks with [`hidden = auto`](https://kamilrybacki.github.io/nemalite/md/growing.md) |

Your functions get the input, the right answer and the given one. They read the input by the names of its features, as in `ticket.flag("mentions_outage")`.

You can narrow a metric down and combine it with others:

| Write | And |
|---|---|
| `.weighted_by("affected_users")` | each input counts as much as this feature says |
| `.when(at_least("affected_users", 1000.0))` | only these inputs count, with the conditions of a [law](laws.md) |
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

## What a goal changes

[`examples/goals.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/goals.rs) trains the same function with different goals. The labels come from operators who agree on clear tickets, but not on those close to the line. These are the results on 100,000 tickets that nobody had seen:

| Goals | Affected users missed | Tickets missed | False alarms | Minutes lost per ticket | Wrong answers |
|---|---|---|---|---|---|
| none | 2.74% | 3.45% | 2.11% | 0.21 | 2.61% |
| at most 1% of tickets missed | 0.79% | 1.11% | 4.44% | 0.46 | 3.19% |
| a miss is ten times as bad | 0.49% | 0.69% | 5.27% | 0.55 | 3.55% |
| the two of `is_urgent` above | 0.47% | 1.72% | 4.95% | 0.39 | 3.73% |

Nothing is free. Fewer misses mean more false alarms. The last network overlooks more tickets than the one before, but they're the small ones, and it wastes less time.

`freeze` tells you what you pay, and `nemalite.lock` keeps the results. So a diff shows what new labels did to them:

```text
  few_overlooked: 0.77%, at most 1%
  little_trouble: 0.3433
  wrong answers to labels it hasn't seen: 3.0%, without the goals 2.6%
```

## How it works

1. Five networks learn from four fifths of the labels each, and are graded on the rest. So every label is graded by a network that hasn't seen it. All metrics are measured there.
2. For each label Nemalite works out what a wrong yes and a wrong no would do to each goal. That is what is at stake.
3. The networks learn again and lean away from the more expensive mistake. A limit that isn't kept gets more expensive, until it is.
4. After four rounds, the stakes that worked best are used to train the network that ships, on all labels.

With `hidden = auto`, the stakes also decide which networks survive. If a network of a fixed size meets all goals anyway, it comes out exactly as it would without them.

The same labels still give the same bytes. It takes longer, though: 2.3 seconds in place of 0.1 for 3,000 labels.

## What to watch out for

- **A limit is about your labels.** In the table above, the limit of 1% was kept with 0.98% on the labels, and it became 1.11% on new tickets. If a limit really matters, ask for a little more than you need.
- **Few labels can't prove much.** If none of 40 outages is missed, the real share can still be 7%. Look at the counts that `freeze` prints, as in `1 of 120`, and label more of what the limit is about.
- **Labels that contradict each other cost a lot.** If 3% of your outages are labelled at random, no network can miss fewer than that, except by saying yes to almost everything. `freeze` would do it. That's why it prints the wrong answers with and without the goals, and why eval cases should have both answers.
- **What must never happen is a [law](laws.md).** A goal is about most inputs, a law about all of them. Laws and eval cases always come first.
- **Numbers don't lean.** For a function that returns a number, goals decide how much each label counts and whether the result is good enough. They don't make it guess higher or lower.
- **Keep your functions simple.** If they use `ln`, `exp` or the like, round the result, or [other machines may get other weights](https://kamilrybacki.github.io/nemalite/md/how-it-works.md#same-labels-same-bytes).
