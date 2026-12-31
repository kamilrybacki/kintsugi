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

/// Of all people hit by an urgent outage, we overlook at most one in a hundred. That has to be 95% sure.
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

- **A limit is about inputs like those with a label.** If tomorrow's outages look different, no test on today's can tell. [Feedback](self-learning.md) can.
- **Labels that contradict each other cost a lot.** If 3% of your outages are labelled at random, no network can miss fewer than that, except by saying yes to almost everything. `freeze` would do it. That's why it prints the wrong answers with and without the goals, and why eval cases should have both answers.
- **What must never happen is a [law](laws.md).** A goal is about most inputs, a law about all of them. Laws and eval cases always come first.
- **Mark facts as facts.** With labels [by people, feedback or a metric](https://kamilrybacki.github.io/nemalite/md/how-it-works.md#when-the-labels-are-facts), networks have masters, also those that sit the exams. Without them, they can be too sure of themselves to keep a tight limit if there are dozens of inputs.
- **Numbers don't lean.** For a function that returns a number, goals decide how much each label counts and whether the result is good enough. They don't make it guess higher or lower.
- **Keep your functions simple.** If they use `ln`, `exp` or the like, round the result, or [other machines may get other weights](https://kamilrybacki.github.io/nemalite/md/how-it-works.md#same-labels-same-bytes).
