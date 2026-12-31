<!-- Generated from docs/source/content.md, see https://kamilrybacki.github.io/nemalite/#feedback -->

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

**Nobody has said anything.** The decision is reported as open once it's dropped. A person or a [language model](feedback.md#a-language-model-as-judge) can look at it later.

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

`learn` turns everything that was said into labels. It also tells you how the function does out there, and what became of your [goals](goals.md) on real decisions:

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

It asks the same model as [`ask`](https://kamilrybacki.github.io/nemalite/md/teachers.md), and it needs the feature `compiler/openai`. Three things keep it honest:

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

A [program that learns](self-learning.md) needs one line. If you want a teacher as well, or weights next to your source code, set it up yourself:

```rust
let config = OnlineTuningConfig {
    // Whenever 100 more decisions have been judged, see whether that makes a better function.
    freeze_every: Some(100),
    // The teacher only knows the description, so it's no judge.
    judge_passes_at: 101,
    ..OnlineTuningConfig::default()
};
compiler::install_with(teacher, config)?;
```

New weights learn from all feedback that [still holds](self-learning.md#when-the-world-changes). They have to pass every eval case, and every law is proven again. With [goals](goals.md), they also have to do better on the newest feedback, which is set aside for that. This is [`examples/feedback.rs`](https://github.com/kamilrybacki/nemalite/blob/main/examples/feedback.rs). Its description says 40% failed requests and 2,500 users, but by now it's 30% and 4,000:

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

- **Logs contain live inputs.** `FileLog` puts a `.gitignore` next to them, and nothing deletes them. The labels that `learn` makes end up in `.nemalite/labels/`, so look at them before you commit. For a [sealed](https://kamilrybacki.github.io/nemalite/md/sealed.md) function, log and labels are encrypted.
- **Whoever gives feedback can change the function.** If that's your customers, a few of them can teach it nonsense, and it counts for more than other labels. Laws and eval cases hold whatever anybody says, so put the limits there, and look at what `learn` adds. The text of a kept decision isn't signed, so don't hand it out either.
- **What people look at is what it learns.** If they only check the alarms, nobody ever finds a missed outage. `review` helps, because half of its rows are random.
- **Feedback can be wrong, too.** A click isn't always a judgement. If it's one person's opinion, use `label --by judge`.
- **Goals need answers, not scores.** A single score is mostly chance, so a limit such as "at most 1% missed" can't be measured with them.
- **On the command line, old feedback stays.** A [running program](self-learning.md#when-the-world-changes) forgets what no longer holds. Labels in your repository are yours, so `freeze` uses all of them, and so does a program with `record_labels`. If the world has changed since, `label --replace` takes a list without the old ones.
- **Contradictions in feedback are settled by majority.** If the same input was right five times and wrong once, the five win. Outcomes of a metric that you add with `label --by metric` stay as they are, all six of them. What a person says with `label --by person` always wins, also in the network that learns while your program runs: a teacher can repeat the opposite as often as it wants.
