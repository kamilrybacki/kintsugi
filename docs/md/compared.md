# Compared with others

There are many ways to let a program learn a decision. Most of them are older than this one. This page compares them, with a benchmark that anybody can [repeat](https://github.com/kamilrybacki/nemalite/tree/main/bench).

- **It was more often right than everybody else here.** On 52 public tables that nobody had looked at, Nemalite gets 15.8% wrong. Of 13 others, the best one gets 16.5%, with settings that were tuned for each table.
- **It's small and fast.** One answer takes 139 nanoseconds in a finished program, code and weights are 14 KB. XGBoost, the fastest and smallest kind of boosting, needs twice as long and nearly twice the space.
- **It's level with a network 7,000 times its size.** [TabPFN](compared.md#with-a-network-that-has-seen-millions-of-tables) has learned from millions of tables before it sees yours. Nemalite was a little ahead, but not by enough to be sure.
- **It keeps its word.** It kept all 62 laws and never refused one. A limit was broken in 2 of 100 runs.
- **It keeps up when the world changes.** On streams of decisions, nobody here was more often right.

## What it takes to beat everybody

That's a big claim, so we wrote down what it takes before we measured anything, together with the rule that decides which tables take part. Both were [published first](https://github.com/kamilrybacki/nemalite/commit/284e41a):

| What it takes | Came true | What came out |
| --- | --- | --- |
| Fewer wrong answers than everybody, on average | yes | 15.8%, and 16.5% for LightGBM, tuned, the next best |
| Better than each of them on more tables than worse | yes | closest with CatBoost: better on 33, worse on 16 |
| Faster and smaller than every forest and all boosting | yes | 139 ns and 14 KB, and 298 ns and 24 KB at best |
| Keeps the limit, never refuses, fewest false alarms | yes | broken in 2% of runs, refused 0 times, 25.3% false alarms, and 28.1% for LightGBM |
| Keeps every law and never refuses | yes | 62 of 62 |

**It was the second exam.** In the first one, on 31 tables, boosting was ahead, and Nemalite refused most laws. [Those results](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/first/summary.md) are still there. Then Nemalite got [masters](how-it-works.md#when-the-labels-are-facts), [pieces](growing.md#from-facts) and [guards](laws.md#a-law-that-is-built-in), and was tried out on these 31. On them it's wrong for 12.8% now and not 13.9%, but that says little, because it was improved until it did well there. So new ones had to be found.

## On tables that nobody picked

The tables are from [PMLB](https://epistasislab.github.io/pmlb/), a public collection. A rule took all that are large enough and that Nemalite hadn't been tried out on. They are about hearts, crabs, penguins, houses, sonar and votes in Congress, and some are made up. They have 2 to 129 inputs and 2 to 6 classes. Where a table has a number to predict, the question is whether it's above the middle. Everybody learned from up to 3,000 rows and was asked about up to 5,000 others.

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

The bigger the circle, the bigger the model. Numbers for all of them, with default settings and with the best of 20 that were tried:

|  | Wrong | Wrong, tuned | Tables where Nemalite is better : worse | One answer | Size | Learning |
| --- | --- | --- | --- | --- | --- | --- |
| **Nemalite** | 15.8% |  |  | 139 ns | 14 KB | 3.1 s |
| Nemalite, 16 neurons | 16.0% |  | 25 : 15 | 40 ns | 3.5 KB | 696 ms |
| LightGBM | 17.2% | 16.5% | 34 : 14 | 977 ns | 50 KB | 17 ms |
| XGBoost | 17.5% | 16.6% | 36 : 12 | 298 ns | 24 KB | 19 ms |
| CatBoost | 16.8% |  | 33 : 16 | 6.0 µs | 292 KB | 670 ms |
| Random forest | 17.6% | 17.0% | 31 : 12 | 1.4 µs | 91 KB | 74 ms |
| Network, 100 neurons | 17.5% |  | 41 : 7 | 210 ns | 7.6 KB | 131 ms |
| Network, 16 neurons | 18.2% |  | 41 : 8 | 87 ns | 3.6 KB | 91 ms |
| Logistic regression | 19.4% | 19.2% | 36 : 15 | 5.0 ns | 0.4 KB | 3 ms |
| Decision tree | 21.4% | 21.9% | 49 : 2 | 2.3 ns | 0.8 KB | 1 ms |

The last columns are medians and belong to the default settings. The one before them compares with whichever of the two is better.

Each line is a table, the golden dot is Nemalite, and the gray ones are the 13 others:

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

**How sure is that?** The lead doesn't hang on one table: whichever you leave out, it stays above 0.6 points. It's there for the 36 small tables with fewer than 1,000 rows (17.0% against 18.0% for the next best) and for the 16 larger ones (12.9% against 13.2%). Nemalite is within one point of the best of 13 others on 41 of the 52. The probabilities are better, too: a loss of 0.35, and 0.38 for tuned XGBoost.

**Where others are better:** mostly where there is little to learn and a straight line does it, such as `bupa` (42% against 37% for logistic regression) and `saheart` (30% against 28%). Boosting is ahead by more than a point on `breast_cancer` (29% against 26%) and `calendarDOW`. [All results](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/summary.md) are in the repository.

**Does it need to find its own size?** Hardly. These are networks with [`hidden = auto`](growing.md#from-facts). With 16 neurons in one layer it's 16.0%, still ahead of all others, with 3.5 KB and 40 nanoseconds per answer.

## With few rows, and with many

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

It's ahead with 50 rows and with 10,000, and with few rows the lead is larger. The more there is to learn from, the closer they get.

## With a network that has seen millions of tables

[TabPFN](https://arxiv.org/abs/2207.01848) works in another way. It's one large network that has learned from millions of made-up tables how to read a new one. It takes your rows along with every question and never learns anything from them for good. It was made for up to 1,000 rows, so here everybody learned from at most 700, on the 50 tables that it accepts:

|  | Wrong | 34 small tables | 16 larger ones | Loss | Nemalite better : worse | Gap to Nemalite, points | Learning |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Nemalite** | 15.9% | 16.8% | 14.0% | 0.35 |  |  | 2.7 s |
| TabPFN | 16.1% | 16.9% | 14.2% | 0.36 | 27 : 20 | -0.4 to +0.8 | 6.5 s, with all answers |
| CatBoost | 17.1% | 18.3% | 14.6% | 0.42 | 35 : 12 | +0.6 to +2.0 | 595 ms |
| LightGBM | 17.5% | 18.5% | 15.3% | 0.46 | 43 : 5 | +1.1 to +2.2 | 16 ms |
| Random forest | 18.0% | 19.0% | 15.7% | 0.49 | 37 : 9 | +1.2 to +3.2 | 74 ms |
| Logistic regression | 19.6% | 21.1% | 16.3% | 0.46 | 35 : 13 | +2.0 to +5.6 | 3 ms |

**That's a draw.** Nemalite is ahead on average and on more tables, which is what we had [asked for beforehand](https://github.com/kamilrybacki/nemalite/commit/8a70fcd). But the lead is so small that other tables of this kind could turn it around. Without `cars`, TabPFN would be ahead by 0.03 points.

**What comes out is something else.** TabPFN's weights are 103 MB. One answer takes about 15 seconds on one CPU core with its most exact setting, or 0.05 seconds each if you ask for 400 at once. It's made for graphics cards, which are much faster at that. Nemalite leaves you a function of 14 KB that answers in 139 nanoseconds, and it can have [laws](laws.md).

This was the first version, from 2022. The newer ones are said to be better, but we can't download their weights here. So we don't know who would win.

## Keeping a limit

Say at most 5% of all yeses may be missed. The others can do that too: you move the line between yes and no until the limit is kept in an exam, and hope. This is what happened on rows that nobody had seen, on tables with two classes, 20 times each:

|  | Broken on new rows | Missed | False alarms | Tables where it refuses |
| --- | --- | --- | --- | --- |
| **Nemalite** | 2% | 3.0% | 25.3% | 0 of 12 |
| Nemalite, on average | 17% | 3.7% | 22.9% | 0 of 12 |
| Random forest, as many as allowed | 31% | 4.6% | 25.9% | 0 of 12 |
| Random forest, same margin | 4% | 3.8% | 28.6% | 0 of 12 |
| LightGBM, as many as allowed | 25% | 4.5% | 25.5% | 0 of 12 |
| LightGBM, same margin | 1% | 3.6% | 28.1% | 0 of 12 |
| Logistic regression, as many as allowed | 45% | 4.9% | 37.5% | 0 of 12 |
| Logistic regression, same margin | 6% | 4.0% | 41.4% | 0 of 12 |

A line that just keeps the limit in the exam breaks it in a quarter to a third of all cases. [Something to spare](goals.md#how-sure-a-limit-is) fixes that for everybody, not only here. Nemalite does it without being told, and pays less for it: of all that keep the limit, it has the fewest false alarms.

## Keeping a rule

In many tables, all rows that one learns from obey some rule. We took the rule with at most two conditions that covers most rows, and asked everybody about 100,000 inputs that it's about. All their values do occur in the table, only not together.

|  | Models that break it | Inputs for which they do | Refused |
| --- | --- | --- | --- |
| Nemalite, with the law | 0% | 0.0% | 0 of 62 |
| Decision tree, tuned | 29% | 7.9% | 0 of 62 |
| Random forest, tuned | 55% | 4.8% | 0 of 62 |
| XGBoost | 60% | 4.0% | 0 of 62 |
| LightGBM, tuned | 62% | 3.5% | 0 of 62 |
| LightGBM | 62% | 4.4% | 0 of 62 |
| XGBoost, tuned | 62% | 3.1% | 0 of 62 |
| CatBoost | 62% | 3.8% | 0 of 62 |
| Random forest | 64% | 3.9% | 0 of 62 |
| Decision tree | 65% | 10.5% | 0 of 62 |
| **Nemalite** | 74% | 4.7% | 0 of 62 |
| Network, 16 neurons | 83% | 8.4% | 0 of 62 |
| Logistic regression, tuned | 83% | 8.9% | 0 of 62 |
| Network, 100 neurons | 86% | 8.7% | 0 of 62 |
| Logistic regression | 90% | 8.4% | 0 of 62 |

All rows obeyed, and still most models break the rule somewhere. A test wouldn't have told, because no row shows it. If the rule is a [law](laws.md), Nemalite never breaks it, and here it never refused either: a network that hasn't learned the law gets a [guard](laws.md#a-law-that-is-built-in).

**Does a law cost anything?** On new rows it was 10.2% wrong with the law and 9.8% without. These rules were only found in up to 3,000 rows, and some of them don't hold for the others. A law is for what must be so, not for what happened to be so far.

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

**Is it the memory or the network?** Both. We gave a random forest [the same memory](self-learning.md#when-the-world-changes). That took it from 15.2% to 14.3%, better than all others here. A network with 16 neurons is still ahead of it, on ten of the fourteen.

**Does it cost something to be ready for change?** Not here. The others have learned from the newest 500 rows in this table, because that's better on average for all of them. If the world stays the same, it's better to learn from everything. Then a random forest gets 14.9% wrong on the first eight streams, LightGBM 15.4% and Nemalite 14.8%. LightGBM is the best one for house and income then, with 13.6% and 15.5%. On the other six streams, that forest gets 18.1% wrong and Nemalite 12.3%.

**What if it finds its own size?** With [`hidden = auto`](growing.md) it's 13.7% as well, with networks of three quarters of the size. It takes twice as long.

## The rules

**For the tables:**

- **The rules came first.** They were pushed before anything was measured, and [`bench/README.md`](https://github.com/kamilrybacki/nemalite/tree/main/bench#tables) has all of them, also what had to be fixed on the way. Nemalite wasn't changed because of the results.
- **Everybody gets the same** rows, columns and one CPU core, with three random splits, or ten if there are fewer than 1,000 rows. Each table counts once. That they have 52 different subjects is also why the mean says little about yours.
- **Tuned** means 20 settings, tried on a quarter of the rows. Nemalite has no settings to tune. Its masters take longer to learn than a single model does, 3 seconds in the middle, about as long as tuning a random forest.
- **Labels are marked as measured** (`--by metric`), because they are. Without that there are no masters.
- **Time and size are those of finished programs.** We turned the models of the others into C and let gcc optimize it, in two ways for trees, and counted the better one. Nemalite is a real `#[nematic_fn]`. The rows come one at a time, in random order. Special compilers for trees may do better.
- **TabPFN came later**, when everybody else had been measured, and with [rules of its own](https://github.com/kamilrybacki/nemalite/tree/main/bench#tables). It isn't one of the 13 others, because it can't take part in all of the exam.
- **Who's missing:** newer versions of TabPFN and its relatives, because we couldn't download their weights here.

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

- **Your table is much larger.** Nobody here had more than 10,000 rows to learn from. We haven't tried what happens with millions, and boosting is made for them.
- **You know that a straight line does it.** Logistic regression is smaller still, and learns in milliseconds.
- **Your data sits in a table and you live in Python.** A random forest or LightGBM is less work, and a point less right is often good enough.
- **You need to know why.** You can read a small decision tree. You can't read this.
- **The input is a text, a picture or a sound.** Ask a [large model](large-models.md).
- **You can write the rule down.** Then do that.
- **It has to be mature.** scikit-learn has been in use for well over a decade. This is a proof of concept.
