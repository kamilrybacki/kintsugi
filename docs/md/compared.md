# Compared with others

There are many ways to let a program learn a decision. Most of them are older than this one, and some are better at parts of it. Here are both.

## Who gets more right

Everybody decides about one row after the other. After each answer they hear what would have been right, and may learn from it. These are the shares of wrong answers, in percent:

| | Nemalite | Random forest | LightGBM | Adaptive random forest, River | Network, scikit-learn | Logistic regression |
|---|---|---|---|---|---|---|
| **All ten** | **11.8** | 14.1 | 14.4 | 15.4 | 20.4 | 19.9 |
| **The world changes halfway** | | | | | | |
| sine | **4.0** | 5.6 | 6.6 | 5.6 | 11.6 | 10.9 |
| mixed | **6.6** | 13.6 | 13.5 | 8.4 | 17.5 | 17.6 |
| agrawal | 9.0 | 11.8 | **8.9** | 20.2 | 19.7 | 24.7 |
| **It changes all the time** | | | | | | |
| hyperplane | 9.4 | 13.7 | 14.8 | 15.6 | 14.4 | **8.5** |
| electricity | 15.3 | 20.8 | 20.6 | **13.1** | 19.1 | 19.0 |
| **It stays about the same** | | | | | | |
| weather | **19.9** | 21.4 | 22.4 | 22.4 | 23.0 | 23.2 |
| phishing | 11.3 | 10.2 | 11.0 | **9.5** | 10.9 | 10.7 |
| bananas | **11.4** | 12.5 | 13.2 | 12.0 | 45.4 | 46.9 |
| segments | 6.0 | **5.5** | 6.1 | 18.6 | 16.7 | 13.3 |
| led | 25.1 | 25.9 | 26.8 | 28.7 | 26.0 | **23.9** |

Nemalite is wrong least often on average. On six of the ten streams somebody else is better, by 2.2 points at most.

**That's the memory, not the network.** We gave a random forest [the same memory](self-learning.md#when-the-world-changes), and it was wrong for 11.5%. So a network of 16 neurons is about as good as a hundred trees, if both know what to forget. It takes 564 bytes and the forest takes a megabyte.

**If nothing ever changes, forget nothing.** The others have learned from the newest 500 rows here, because that's better for all of them on average. A forest that learns from all rows beats everybody on four of the streams that stay about the same: 4.2% on segments, 9.4% on phishing, and just ahead of Nemalite on weather and bananas. On the three where the world changes halfway, it's wrong for 11%, 40% and 23%.

The rules:

- **These streams were set aside.** Nemalite was improved on seven other ones. After that, these were measured, and nothing was changed because of them. One generator, agrawal, is in both groups, with other functions.
- **Everybody has default settings.** Nobody gets a law or an eval case. The network of scikit-learn has 16 neurons, like ours. With some tuning for each stream, all of them could do better.
- **The others learn about as often.** River learns from every row. The rest is trained again whenever there is a twentieth more to learn from, and after 100 rows at the latest.
- **Most of the streams are made up.** Electricity, weather, phishing and segments are recorded. Bananas is an artificial set of points. The other five come from generators that people use to test such methods, and their numbers are means of three runs.
- **You can repeat it** with [`bench/`](https://github.com/kamilrybacki/nemalite/tree/main/bench).

## What it takes

| | Size | One answer |
|---|---|---|
| Nemalite | 564 bytes | about 35 nanoseconds, from Rust |
| Logistic regression | 1.4 KB | 0.2 ms, from Python |
| Network, scikit-learn | 18 KB | 0.2 ms |
| Adaptive random forest, River | 105 KB | 0.02 ms |
| LightGBM | 246 KB | 0.5 ms |
| Random forest | 973 KB | 4 ms |

The sizes are for electricity, as Python stores them after the newest 500 rows. River has learned from all of them. Most of the time goes to Python itself, and there are tools that turn some of these into C.

Training is where Nemalite is slow. For 3,000 rows it kept a CPU core busy for 12 to 20 seconds, about as long as the forest. For the 5,000 of electricity it took 73, because prices kept surprising it and it tried 427 times. LightGBM took 4 seconds on average and River less than one.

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

- **Your data sits in a table and stays the same.** A random forest or LightGBM in Python is less work, and often better.
- **You have hundreds of columns.** Nothing here was measured with more than 18.
- **You need to know why.** You can read a small decision tree. You can't read this.
- **The input is a text, a picture or a sound.** Ask a [large model](large-models.md).
- **You can write the rule down.** Then do that.
- **It has to be mature.** scikit-learn has been in use for well over a decade. This is a proof of concept.
