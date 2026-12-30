# Benchmark

Compares Nemalite with other ways to learn a decision. The results are on the page
[Compared with others](https://kamilrybacki.github.io/nemalite/#compared), and as they came out in
[`results/`](results/).

There are two kinds of data. In a **table**, all rows are there from the beginning. In a **stream**, each row has to
be answered before the right answer comes in.

## Tables

`native/` has a program that turns the models of the others into C, and one that freezes Nemalite for every table. Both
say how long an answer takes and how big the result is.

```sh
pip install numpy pandas scipy pyyaml scikit-learn lightgbm xgboost-cpu catboost
cargo build --release -p bench
python3 bench/tables.py tables exam
for what in tables labels rows limits laws; do python3 bench/run.py tables bench/results $what; done
python3 bench/native/native.py tables bench/results/native.csv     # with nothing else running
python3 bench/report.py && python3 docs/source/build.py
```

It takes about four hours on two cores, and the third exam another four. `report.py` turns the results into
[tables](results/summary.md) and charts, and the website inserts them. So nobody copies a number.

| Folder | What |
|---|---|
| [`results/third/`](results/third/) | the third exam, 313 tables and 14 others |
| [`results/`](results/) | the second one, with the Nemalite of that day |
| [`results/after/`](results/after/) | today's Nemalite on the same tables: only time, size, limits and laws, which don't get better by having seen a table |
| [`results/first/`](results/first/) | the first one |

There have been three exams. In the [first one](results/first/summary.md), on 31 tables, Nemalite had fewer wrong answers than most, but XGBoost,
LightGBM and CatBoost had fewer than Nemalite. It refused most laws and two of eight limits. Then it was improved on these tables, so they
say nothing about it any more. They are in `tune` now.

In the [second one](results/summary.md), on 52 tables that nobody had looked at, Nemalite was ahead of all 13 others, but it was a draw with TabPFN. It was
improved again, and so these tables say nothing about it any more, either. The third one has 313 new tables and everybody at once,
and Nemalite was ahead of all 14.

These rules were written down and pushed before anything was measured in the second exam:

- **Nobody picked the tables.** They are those of [PMLB](https://epistasislab.github.io/pmlb/) that weren't in the first exam: all with a
  class to predict and at least 200 rows, and all with a number to predict and at least 1,000 rows. At most 60 columns and 10 classes. Without the
  ones that PMLB calls deprecated. If several describe the same things or come from the same generator, the first
  name counts, and none of them if one is in `tune`. That makes 52. `tables.py` has the rule and all exceptions.
- **For a number, the question is whether it's above the middle value.** Grinsztajn et al. did the same in the
  [benchmark](https://arxiv.org/abs/2207.08815) that is known for trees being ahead.
- **The version is the one of the commit with these rules.** Nothing about how it learns changes because of what comes out.
- **Everybody gets the same.** Up to 3,000 rows to learn from, but at most 7 of 10, the same columns, categories as flags, one CPU core. Up
  to 5,000 other rows are asked about. That happens with three random splits, or ten if there are fewer than 1,000 rows. Each table counts once.
- **Categories are known beforehand.** Which ones get a flag of their own, and the middle value for a gap, come from the
  whole table and not only from the rows to learn from. No class is involved, and it's the same for everybody. How far
  a number reaches comes from the rows to learn from.
- **Everybody has default settings**, and most of the others are also tuned: 20 settings tried on a quarter of the
  rows, the best one trained on all. Nemalite has `hidden = auto`, and once more a fixed size of 16 neurons. Labels
  are marked as measured (`--by metric`), as the command line does for recorded outcomes.
- **Limits:** at most 5% of misses, on tables with two classes and at least 300 yeses to ask about, 20 splits. The
  others get the line that keeps the limit in five exams, once as it is and once with the margin that Nemalite uses.
- **Laws:** on tables with two classes. The rule is the one with at most two conditions that covers most rows and that all
  of them obey. It counts how many models break it for at least one of 100,000 inputs that are made of values that do
  occur.
- **All results are published**, also where Nemalite loses.

**What it takes to beat everybody** was written down as well. All of it has to be true, or the website says that it isn't:

1. Fewer wrong answers than each of the 13 others, on average over all tables.
2. Against each of them alone, better on more tables than worse.
3. A faster answer and a smaller program than every forest and every kind of boosting, in the middle over all tables.
4. The limit is broken in at most 5 of 100 runs and never refused, with fewer false alarms than everybody who keeps the same margin.
5. No law is ever broken and none is refused.

**TabPFN came later.** It's a large network that has learned from millions of made-up tables how to read a new one, and
at first its weights couldn't be downloaded here. Those of the [first version](https://github.com/PriorLabs/TabPFN/tree/tabpfn_v1) can.
Everybody else had been measured by then, and nothing about them changes any more. These rules were pushed before TabPFN saw a table in `exam`:

- **It plays at home.** It was made for up to 1,000 rows and refuses more than 100 columns. So everybody has at most 700 rows
  to learn from, and the two tables with more than 100 columns don't count. That leaves 50.
- **It has its most exact setting**, 32 voices as in its paper instead of 3.
- **The others are those that were asked at 700 rows anyway:** Nemalite, logistic regression, random forest, LightGBM and
  CatBoost, with the same rows and the same questions.
- **It counts like everybody else:** fewer wrong answers on average, and better on more tables than worse. If Nemalite loses, the website says so.

By mistake, a first run began a few minutes before these rules were pushed. It was thrown away, and nobody had looked at it.

`pip install torch`, `pip install --no-deps tabpfn==0.1.11`, and the
[weights](https://raw.githubusercontent.com/PriorLabs/TabPFN/tabpfn_v1/tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42.cpkt)
go into the folder `models_diff` of the package. Then `python3 bench/pretrained.py tables bench/results second`.

**A third exam, against everybody at once.** With TabPFN it was a draw: 15.9% against 16.1% wrong, better on 27 tables and
worse on 20. That's no win. So Nemalite was improved again, on the tables of both exams and on a third of a new collection, and all of
that says nothing about it any more. The other two thirds are the third exam. These rules were pushed before anybody
had seen anything of them but how many there are in the index:

- **The tables** come from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), the data that packages for R bring along. They are from
  medicine, farming, economics, politics and sports, and nobody collected them to compare how machines learn. `rtables.py` has the rule, and a
  lottery decides which package is for improving and which is for the exam. At most ten tables of one package take part,
  with at least 200 rows and three columns to decide from, and with at most 100 inputs, or TabPFN would refuse. Whatever
  is there twice, or has been in an exam before, is out.
- **The question** comes from a rule, too: the last column with two values, or else the last category with up to ten, or else whether the
  last number is above the middle. No answer may be more common than 90%.
- **Everybody takes part:** the 13 others with their default settings and tuned, as before, and TabPFN with 32 voices.
- **Everybody gets the same**, and TabPFN plays at home: up to 1,000 rows to learn from, but at most 7 of 10, and up to 1,000 others to be
  asked about. With two random splits, or three if there are fewer than 1,000 rows. Each table counts once.
- **The version is the one of the commit with these rules.** Whatever comes out is published.

This time, a lead that could be luck isn't enough. **What it takes to beat everybody:**

1. Fewer wrong answers on average than each of the 14 others, by so much that it would be the same with other tables of this
   kind, 19 times out of 20: the whole interval of the gap is above zero, for each of them.
2. Against each of them alone, better on more tables than worse.

```sh
python3 bench/rtables.py rtables exam
python3 bench/run.py rtables bench/results/third third
python3 bench/pretrained.py rtables bench/results/third third
```

One thing changed on the way to the third exam: `gt-constants` has constants of physics, up to 10⁵⁰. That doesn't fit into 32 bits,
and decision trees, forests, XGBoost and Nemalite all refuse it. So it's out, which leaves 313 tables. The measurement had
stopped there, and nobody had looked at any result.

One thing changed on the way to the second exam: for limits, everybody would have been asked about all rows that nobody learned from. One table has
a million of them, which would have taken half a day. So it's 50,000 at most. There was no result for any limit yet.

And some things on the way to the first one:

- `titanic` has gaps, and no rule said what to do with them. They get the middle value of their column, and a flag
  says so, for everybody. Nobody had looked at a result by then.
- Nemalite needs two eval cases, and those of the benchmark contradicted some of the laws. That was a mistake of the
  benchmark. Only this one line was measured again, and it still refused most of the laws.
- The first summary of the limits compared averages over different tables, because Nemalite refused two of them. That
  made it look better than it was. Now only tables count for which everybody has an answer.
- On `yeast`, 1 in 200 answers of a model in C is another one than in Python, because C adds 32-bit numbers here. The
  measurement of time allows for 1 in 100.

## Streams

```sh
pip install river scikit-learn lightgbm
python3 bench/streams.py streams exam
python3 bench/others.py streams 3 > others.csv

cargo build --release -p bench
python3 bench/score.py streams 3 > nemalite.csv
```

`target/release/bench <stream.csv>` prints one answer per row. The right ones are in the last column of the stream. `EVENTS=1` also prints
what it did in the background, and `HIDDEN=auto` lets the network find its own size.

**The streams in `exam` are for measuring, never for improving.** Whoever changes how Nemalite learns uses those
in `tune`, and measures the others once at the end. If somebody has looked at them while changing something, they
are worth nothing any more, and new ones are needed.

Measuring again is fine, as long as nothing is changed because of what comes out.

They had to be replaced twice in December 2026. The first two exams are part of `tune` now.
