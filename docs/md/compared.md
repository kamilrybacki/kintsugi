# Compared with others

There are many ways to let a program learn a decision. Most of them are older than this one, and some are better at parts of it. This page says which, with a benchmark that anybody can [repeat](https://github.com/kamilrybacki/nemalite/tree/main/bench).

- **It's about as often right as much bigger models.** On 31 public tables, Nemalite gets 14.1% wrong, and boosting at its best 13.3 to 13.9%. On 19 of them it's within one point of the best of 13 others. Boosting still wins on more tables than it loses.
- **It's small and fast.** One answer takes 94 nanoseconds in a finished program. LightGBM needs 43 times as long and takes 32 times the space, a random forest 32 times as long and 74 times the space.
- **It keeps up when the world changes.** On streams of decisions, nobody here was more often right.
- **It doesn't break its word, but it doesn't always give it.** A law is always kept and a limit nearly always, or there are no weights. On tables with dozens of inputs there often are none.

## On tables that nobody picked

The tables are from [PMLB](https://epistasislab.github.io/pmlb/), a public collection. A rule decided which of them take part, and it was [published](https://github.com/kamilrybacki/nemalite/commit/64453a5) before anything was measured. They are about thyroids, mushrooms, spam, chess, car crashes, telescopes and phone contracts, with 6 to 287 inputs and 2 to 10 classes. Everybody learned from up to 3,000 rows and was asked about up to 5,000 others.

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

The bigger the circle, the bigger the model. Numbers for all of them, with default settings and with the best of 20 that were tried:

|  | Wrong | Wrong, tuned | Tables where Nemalite is better : worse | One answer | Size | Learning |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 13.8% | 13.3% | 7 : 22 | 1.2 µs | 55 KB | 105 ms |
| LightGBM | 13.9% | 14.3% | 12 : 17 | 4.1 µs | 170 KB | 134 ms |
| **Nemalite, `hidden = auto`** | 13.9% |  | 10 : 16 | 93 ns | 5.7 KB | 371 ms |
| CatBoost | 13.9% |  | 7 : 23 | 6.2 µs | 804 KB | 1.9 s |
| **Nemalite** | 14.1% |  |  | 94 ns | 5.3 KB | 155 ms |
| Network, 100 neurons | 14.4% |  | 19 : 10 | 288 ns | 12 KB | 905 ms |
| Random forest | 15.4% | 14.4% | 12 : 17 | 3.0 µs | 392 KB | 192 ms |
| Network, 16 neurons | 16.2% |  | 24 : 6 | 143 ns | 4.7 KB | 612 ms |
| Logistic regression | 19.3% | 19.1% | 21 : 8 | 14 ns | 1.0 KB | 11 ms |
| Decision tree | 19.4% | 20.1% | 24 : 5 | 4.1 ns | 4.9 KB | 6 ms |

The last columns are medians and belong to the default settings. The one before them compares with whichever of the two is better.

**How close is it?** One table decides a lot here. In `parity5+5`, the answer depends on five inputs together and on none of them alone. Nemalite gets all of it right, and CatBoost 23% wrong. Without that table, it's 14.6% for Nemalite, 14.4% with `hidden = auto`, and 13.6% for CatBoost, the best one then. So it's a point behind the best.

Each line is a table, the golden dot is Nemalite, and the gray ones are the 13 others:

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

**Where trees are clearly better:** wine (41% against 32%), credit (30% against 23%) and `ring` (6% against 3%, or 4% with `hidden = auto`). [All results](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/summary.md) are in the repository, also with the loss of the probabilities. There, boosting is ahead by more: how sure Nemalite says it is deserves less trust than what it says.

## With few rows, and with many

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

Fewer rows don't change the picture. From 200 rows on, Nemalite is ahead by a bit, but that's `parity5+5` again. Without it, CatBoost stays half a point to a point ahead at every size, and the others are behind both or level with Nemalite. On the six tables that have enough rows for it, Nemalite learned from 30,000 of them and got 20.3% wrong. A random forest got 19.7% and LightGBM 20.4%.

## Keeping a limit

Say at most 5% of all yeses may be missed. The others can do that too: you move the line between yes and no until the limit is kept in an exam, and hope. This is what happened on rows that nobody had seen, on tables with two classes, 20 times each:

|  | Broken on new rows | Missed | False alarms | Tables where it refuses |
| --- | --- | --- | --- | --- |
| **Nemalite** | 1% | 2.4% | 16.4% | 2 of 8 |
| Nemalite, on average | 7% | 2.8% | 14.5% | 2 of 8 |
| Random forest, as many as allowed | 22% | 4.1% | 9.7% | 0 of 8 |
| Random forest, same margin | 1% | 3.3% | 11.3% | 0 of 8 |
| LightGBM, as many as allowed | 26% | 4.2% | 9.6% | 0 of 8 |
| LightGBM, same margin | 6% | 3.3% | 11.2% | 0 of 8 |
| Logistic regression, as many as allowed | 35% | 4.6% | 29.4% | 0 of 8 |
| Logistic regression, same margin | 8% | 3.6% | 31.6% | 0 of 8 |

A line that just keeps the limit in the exam breaks it in a quarter to a third of all cases. [Something to spare](goals.md#how-sure-a-limit-is) fixes that for everybody, not only here. Nemalite does it without being told.

It pays for it with more false alarms than trees, most of all on `spambase` and `ring`. And for `adult` and `churn` it had no answer. With so many inputs, the networks that sit the exams are too sure of themselves, and no line is far enough to one side. With the same margin, the others kept the limit there most of the time, for 45% false alarms and more.

## Keeping a rule

In many tables, all rows that one learns from obey some rule. In `spambase`, no mail is spam if more than one word in a hundred is "george", because that's whose mail it is. We took the rule with at most two conditions that covers most rows, and asked everybody about 100,000 inputs that it's about. All their values do occur in the table, only not together.

|  | Models that break it | Inputs for which they do | Refused |
| --- | --- | --- | --- |
| Nemalite, with the law | 0% | 0.0% | 23 of 26 |
| LightGBM | 74% | 4.8% | 0 of 26 |
| LightGBM, tuned | 78% | 5.3% | 0 of 26 |
| XGBoost, tuned | 78% | 6.3% | 0 of 26 |
| Decision tree, tuned | 78% | 18.1% | 0 of 26 |
| XGBoost | 81% | 6.1% | 0 of 26 |
| Decision tree | 93% | 17.3% | 0 of 26 |
| Random forest, tuned | 93% | 7.9% | 0 of 26 |
| CatBoost | 96% | 7.7% | 0 of 26 |
| Random forest | 100% | 6.7% | 0 of 26 |
| Network, 100 neurons | 100% | 11.5% | 0 of 26 |
| **Nemalite** | 100% | 12.1% | 0 of 26 |
| Network, 16 neurons | 100% | 13.1% | 0 of 26 |
| Logistic regression, tuned | 100% | 13.3% | 0 of 26 |
| Logistic regression | 100% | 13.6% | 0 of 26 |

All rows obeyed, and still about three quarters of the models or more break the rule somewhere. A test wouldn't have told, because no row shows it. If the rule is a [law](laws.md), Nemalite never breaks it. But mostly it refused: 23 of 26 times it found no network that keeps the rule for every input there could be, whether it makes sense or not. With 10 to 100 inputs, that's asking a lot. In the examples on this website it's 3 to 6 inputs, and there it works.

If you have a simple rule and dozens of inputs, put an `if` in front of the function. That works with every model.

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

**Is it the memory or the network?** Both. We gave a random forest [the same memory](self-learning.md#when-the-world-changes). That took it from 15.2% to 14.3%, better than all others here. A network with 16 neurons is still ahead of it, on ten of the fourteen.

**Does it cost something to be ready for change?** Not here. The others have learned from the newest 500 rows in this table, because that's better on average for all of them. If the world stays the same, it's better to learn from everything. Then a random forest gets 14.9% wrong on the first eight streams, LightGBM 15.4% and Nemalite 14.8%. LightGBM is the best one for house and income then, with 13.6% and 15.5%. On the other six streams, that forest gets 18.1% wrong and Nemalite 12.3%.

**What if it finds its own size?** With [`hidden = auto`](growing.md) it's 13.7% as well, with networks of three quarters of the size. It takes twice as long.

## The rules

**For the tables:**

- **The rules came first.** They were pushed before the first measurement, and [`bench/README.md`](https://github.com/kamilrybacki/nemalite/tree/main/bench#tables) has all of them, also what had to be fixed on the way. Nemalite wasn't changed because of the results.
- **Everybody gets the same** rows, columns and one CPU core, with three random splits. Each table counts once. That they have 31 different subjects is also why the mean says little about yours.
- **Tuned** means 20 settings, tried on a quarter of the rows. Nemalite looks for its own settings while it learns, with the same rows.
- **Time and size are those of finished programs.** We turned the models of the others into C and let gcc optimize it, in two ways for trees, and counted the better one. Nemalite is a real `#[nematic_fn]`. The rows come one at a time, in random order. Special compilers for trees may do better.
- **Who's missing:** TabPFN and its relatives, because we couldn't download their weights here. They are strong on tables of this size, and they are large.

**For the streams:**

- **These streams were set aside.** Nothing was ever changed because of them. They were measured twice: when nobody had run anything on them before, and again after learning had become three times faster. It was 13.65% the first time and 13.73% the second time, so being faster cost nothing here. The table shows the second time.
- **It was the third time.** After the first two rounds we looked at what went wrong, and improved Nemalite with that. In the second one, a forest with the same memory was clearly better, and one kind of stream had fooled the exam that decides what to forget. So those streams don't count any more. They are among the 31 that Nemalite was improved on.
- **Everybody has default settings.** Nobody gets a law or an eval case. The network of scikit-learn has 16 neurons, like ours. With some tuning for each stream, all of them could do better.
- **The others learn about as often.** River learns from every row. The rest is trained again whenever there is a twentieth more to learn from, and after 100 rows at the latest.
- **Numbers from generators are means of three runs.** The recorded streams have up to 5,000 rows and ran once. Differences of half a point on a single stream mean little.
- **You can repeat it** with [`bench/`](https://github.com/kamilrybacki/nemalite/tree/main/bench).

## What the others don't do

The libraries above don't prove a rule for you. A forest with 99% right answers can still send the one refund that must never go out, and you find out when it does. Here you write that down as a [law](laws.md), and until it's proven for every input there are no new weights, however good they are. The same goes for [goals](goals.md) and [eval cases](cli.md).

It's also one crate instead of a second language, a model server and a pipeline between them. The function is declared in the code that calls it, and if it doesn't fit any more, that code doesn't compile.

## Others with a similar idea

| | What it does | Take it if |
|---|---|---|
| [Program-as-Weights](https://arxiv.org/abs/2607.02512) | Turns a description into a small neural program that runs next to a language model with 0.6 billion weights | the input is text |
| [SmartChoices](https://arxiv.org/abs/2304.13033) | Google's way to put a learned choice into ordinary software, trained from feedback | you want to read how that works in a large company |
| [Vehicle](https://github.com/vehicle-lang/vehicle) | A language for what a network has to fulfil, with a prover behind it and a bridge to Agda | you have a network already, or need to prove more than Nemalite's laws can say |
| [emlearn](https://github.com/emlearn/emlearn) | Turns models from scikit-learn and Keras into C | it's for a microcontroller and never learns there |

## When to take something else

- **You have many columns and few rows.** Trees cope better with that, as with ionosphere.
- **A point more or less decides, and size doesn't.** Then take tuned boosting.
- **The same input comes up again and again, with different outcomes.** `freeze` keeps one label for each input, so it can't tell what happens more often. On a table that we tried this out with, that cost six points.
- **Your data sits in a table and you live in Python.** A random forest or LightGBM is less work, and if nothing ever changes it's about as good.
- **You need to know why.** You can read a small decision tree. You can't read this.
- **The input is a text, a picture or a sound.** Ask a [large model](large-models.md).
- **You can write the rule down.** Then do that.
- **It has to be mature.** scikit-learn has been in use for well over a decade. This is a proof of concept.
