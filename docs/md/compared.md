# Compared with others

There are many ways to let a program learn a decision. Most of them are older than this one. This page compares them, with a benchmark that anybody can [repeat](https://github.com/kamilrybacki/nemalite/tree/main/bench).

- **It was more often right than everybody else here.** On 313 public tables that nobody had looked at, Nemalite gets 16.6% wrong. Of 14 others, the best one gets 17.2%: XGBoost, with settings that were tuned for each table. No lead is so small that it could be luck.
- **That goes for a network 7,000 times its size, too.** [TabPFN](compared.md#a-network-that-has-seen-millions-of-tables) has learned from millions of tables before it sees yours, and gets 18.5%.
- **It's small and fast.** One answer takes 139 nanoseconds in a finished program, code and weights are 14 KB. XGBoost, the fastest and smallest kind of boosting, needs 298 nanoseconds and 24 KB.
- **It keeps its word.** It kept all 62 laws and never refused one. A limit was broken in 3 of 100 runs.
- **It keeps up when the world changes.** On streams of decisions, nobody here was more often right.

## What it takes to beat everybody

That's a big claim, so we wrote down what it takes before anybody had seen a table, together with the rule that decides which tables take part. Both were [published first](https://github.com/kamilrybacki/nemalite/commit/2d703cc):

| What it takes | Came true | What came out |
| --- | --- | --- |
| Fewer wrong answers than each of the 14 others, by so much that it isn't luck | yes | 16.6%. Closest is XGBoost, tuned with 17.2%, and the gap is 0.32 to 0.79 points |
| Better than each of them on more tables than worse | yes | closest with XGBoost, tuned: better on 168, worse on 77 |

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

Each line is one of the others: how many more wrong answers in 100 it gives than Nemalite. The bar says where that would be with other tables of this kind, 19 times out of 20. None of them reaches the golden line.

**It was the third exam.** In the [first one](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/first/summary.md), on 31 tables, boosting was ahead. In the second one, on 52, Nemalite was ahead of all 13 others, but it was a draw with TabPFN. Each time we looked at what went wrong and improved Nemalite until it did well there: first it got [masters](how-it-works.md#when-the-labels-are-facts), [pieces](growing.md#from-facts) and [guards](laws.md#a-law-that-is-built-in), then more masters and [cuts](growing.md#from-facts). After that, those tables say nothing about it any more, so new ones had to be found.

## On tables that nobody picked

The tables come from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), the data that packages for R bring along. They are about hospitals, harvests, elections, baseball players, brain scans and ketchup, and nobody collected them to compare how machines learn. A rule took all that fit, and another rule picked the question: the last column with a yes or a no, or else the last category, or else whether the last number is above the middle. Everybody learned from up to 1,000 rows and was asked about up to 1,000 others.

**How sure is that?** The lead doesn't hang on one table, nor on one package: whichever you leave out, it stays at half a point or more. It's there for the 142 tables with fewer than 1,000 rows (17.9% against 18.7% for the next best) and for the 171 larger ones (15.5% against 16.0%). The probabilities are better, too.

**Where others are better:** on 115 of the 313 tables, nobody was better than Nemalite, and on 226 it was at most a point behind the best of the 14, whichever that was. It's furthest behind where there is hardly anything to learn, or where a straight line does it: who got the Z in a [game of words](https://vincentarelbundock.github.io/Rdatasets/doc/Stat2Data/WordsWithFriends.html) (51% against 45% for logistic regression), or which of three groups of students somebody belongs to, judging by five traits of character (42% against 36% for a plain network). [All numbers](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/summary.md) are in the repository, for [every table](https://github.com/kamilrybacki/nemalite/blob/main/bench/results/third/third.csv), too.

**Does it need to find its own size?** Yes. This is [`hidden = auto`](growing.md#from-facts). With 16 neurons in one layer it's 18.1%, still ahead of everybody with default settings but CatBoost, and behind boosting that was tuned.

## How fast and how small

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

The bigger the circle, the bigger the model. The share of wrong answers is that of the 313 tables, with default settings and with the best of 20 that were tried. The next column compares with whichever of the two is better. Time and size are for finished programs, in the middle over 52 other tables, and belong to the default settings:

|  | Wrong | Wrong, tuned | Tables where Nemalite is better : worse | One answer | Size | Learning |
| --- | --- | --- | --- | --- | --- | --- |
| **Nemalite** | 16.6% |  |  | 139 ns | 14 KB | 3.9 s |
| XGBoost | 18.4% | 17.2% | 168 : 77 | 298 ns | 24 KB | 17 ms |
| LightGBM | 18.5% | 17.5% | 165 : 69 | 977 ns | 50 KB | 16 ms |
| Random forest | 19.1% | 17.5% | 178 : 61 | 1.4 µs | 91 KB | 78 ms |
| CatBoost | 17.8% |  | 173 : 67 | 6.0 µs | 292 KB | 518 ms |
| Decision tree | 20.5% | 19.7% | 202 : 46 | 2.3 ns | 0.8 KB | 1 ms |
| Logistic regression | 21.1% | 20.7% | 200 : 51 | 5.0 ns | 0.4 KB | 3 ms |
| Network, 100 neurons | 21.3% |  | 249 : 31 | 210 ns | 7.6 KB | 190 ms |
| Network, 16 neurons | 22.0% |  | 254 : 30 | 87 ns | 3.6 KB | 121 ms |

## A network that has seen millions of tables

[TabPFN](https://arxiv.org/abs/2207.01848) works in another way. It's one large network that has learned from millions of made-up tables how to read a new one. It takes your rows along with every question and never learns anything from them for good. It was made for up to 1,000 rows and 100 columns, and that's why nobody had more in this exam. Still, Nemalite was more often right on 168 tables, and less often on 76. In the exam before, with a Nemalite that knew less, it had been a draw.

**What comes out is something else, too.** TabPFN's weights are 103 MB. One answer takes about 15 seconds on one CPU core with its most exact setting, or 0.05 seconds each if you ask for 400 at once. It's made for graphics cards, which are much faster at that. Nemalite leaves you a function of 14 KB that answers in 139 nanoseconds, and it can have [laws](laws.md).

This was the first version, from 2022. The newer ones are said to be better, but we can't download their weights here. So we don't know who would win.

## With few rows, and with many

This is from the second exam, with the Nemalite of that day and 52 tables from [PMLB](https://epistasislab.github.io/pmlb/), another public collection:

[There's a chart of this on the website](https://kamilrybacki.github.io/nemalite/#compared)

It was ahead with 50 rows and with 10,000, and with few rows the lead was larger. The more there is to learn from, the closer they get.

## Keeping a limit

Say at most 5% of all yeses may be missed. The others can do that too: you move the line between yes and no until the limit is kept in an exam, and hope. This is what happened on rows that nobody had seen, on those of the 52 tables with two classes and enough rows, 20 times each:

|  | Broken on new rows | Missed | False alarms | Tables where it refuses |
| --- | --- | --- | --- | --- |
| **Nemalite** | 3% | 3.0% | 25.1% | 0 of 12 |
| Random forest, as many as allowed | 31% | 4.6% | 25.9% | 0 of 12 |
| Random forest, same margin | 4% | 3.8% | 28.6% | 0 of 12 |
| LightGBM, as many as allowed | 25% | 4.5% | 25.5% | 0 of 12 |
| LightGBM, same margin | 1% | 3.6% | 28.1% | 0 of 12 |
| Logistic regression, as many as allowed | 45% | 4.9% | 37.5% | 0 of 12 |
| Logistic regression, same margin | 6% | 4.0% | 41.4% | 0 of 12 |

A line that just keeps the limit in the exam breaks it in a quarter to almost half of all cases. [Something to spare](goals.md#how-sure-a-limit-is) fixes that for everybody, not only here. Nemalite does it without being told, and pays less for it: of all that keep the limit, it has the fewest false alarms.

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
| **Nemalite** | 72% | 4.9% | 0 of 62 |
| Network, 16 neurons | 83% | 8.4% | 0 of 62 |
| Logistic regression, tuned | 83% | 8.9% | 0 of 62 |
| Network, 100 neurons | 86% | 8.7% | 0 of 62 |
| Logistic regression | 90% | 8.4% | 0 of 62 |

All rows obeyed, and still most models break the rule somewhere. A test wouldn't have told, because no row shows it. If the rule is a [law](laws.md), Nemalite never breaks it, and here it never refused either: a network that hasn't learned the law gets a [guard](laws.md#a-law-that-is-built-in).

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

**Is it the memory or the network?** Both. We gave a random forest [the same memory](self-learning.md#when-the-world-changes). That took it from 15.2% to 14.3%, better than all others here. A network with 16 neurons is still ahead of it, on ten of the fourteen.

**Does it cost something to be ready for change?** Not here. The others have learned from the newest 500 rows in this table, because that's better on average for all of them. If the world stays the same, it's better to learn from everything. Then a random forest gets 14.9% wrong on the first eight streams, LightGBM 15.4% and Nemalite 14.8%. LightGBM is the best one for house and income then, with 13.6% and 15.5%. On the other six streams, that forest gets 18.1% wrong and Nemalite 12.3%.

**What if it finds its own size?** With [`hidden = auto`](growing.md) it's 13.7% as well, with networks of three quarters of the size. It takes twice as long.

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

- **Your table is much larger.** Nobody here had more than 10,000 rows to learn from, and mostly it was 1,000. We haven't tried what happens with millions, and boosting is made for them.
- **You know that a straight line does it.** Logistic regression is smaller still, and learns in milliseconds.
- **Your data sits in a table and you live in Python.** A random forest or LightGBM is less work, and one or two points less right is often good enough.
- **You need to know why.** You can read a small decision tree. You can't read this.
- **The input is a text, a picture or a sound.** Ask a [large model](large-models.md).
- **You can write the rule down.** Then do that.
- **It has to be mature.** scikit-learn has been in use for well over a decade. This is a proof of concept.
