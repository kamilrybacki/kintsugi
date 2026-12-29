# Compared with others

There are many ways to let a program learn a decision. Most of them are older than this one, and some are better at parts of it. This page says which.

## Who gets more right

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

- **These streams were set aside.** Nothing was ever changed because of them. They were measured twice: when nobody had run anything on them before, and again after learning had become three times faster. It was 13.65% the first time and 13.73% the second time, so being faster cost nothing here. The table shows the second time.
- **It was the third time.** After the first two rounds we looked at what went wrong, and improved Nemalite with that. In the second one, a forest with the same memory was clearly better, and one kind of stream had fooled the exam that decides what to forget. So those streams don't count any more. They are among the 31 that Nemalite was improved on.
- **Everybody has default settings.** Nobody gets a law or an eval case. The network of scikit-learn has 16 neurons, like ours. With some tuning for each stream, all of them could do better.
- **The others learn about as often.** River learns from every row. The rest is trained again whenever there is a twentieth more to learn from, and after 100 rows at the latest.
- **Numbers from generators are means of three runs.** The recorded streams have up to 5,000 rows and ran once. Differences of half a point on a single stream mean little.
- **You can repeat it** with [`bench/`](https://github.com/kamilrybacki/nemalite/tree/main/bench).

## What it takes

| | Size | One answer | Learning, per stream |
|---|---|---|---|
| Nemalite | 0.9 KB | about 10 nanoseconds, from Rust | 1 second |
| Logistic regression | 1.7 KB | 0.2 ms, from Python | 0.3 seconds |
| Network, scikit-learn | 21 KB | 0.2 ms | 8 seconds |
| LightGBM | 238 KB | 0.5 ms | 1.2 seconds |
| Random patches, River | 517 KB | 0.02 ms | 0.4 seconds |
| Random forest | 1.6 MB | 4 ms | 7 seconds |

The sizes are for telephone, as Python stores them. Most of the time for an answer goes to Python itself, and there are tools that turn some of these into C. Learning is the time that one CPU core needs for all of a stream, 3,500 rows on average. All of it was measured on the same 2-core cloud machine.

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
- **Your data sits in a table and you live in Python.** A random forest or LightGBM is less work, and if nothing ever changes it's about as good.
- **You need to know why.** You can read a small decision tree. You can't read this.
- **The input is a text, a picture or a sound.** Ask a [large model](large-models.md).
- **You can write the rule down.** Then do that.
- **It has to be mature.** scikit-learn has been in use for well over a decade. This is a proof of concept.
