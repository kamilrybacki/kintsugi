---
name: nemalite
description: Add or change a nematic function in a Rust project with Nemalite (`#[nematic_fn]`), a tiny network trained from a description, eval cases and laws and compiled into the binary. Use it when someone wants a fast local classifier, score or routing decision over a handful of numbers and flags, wants to replace an LLM call on structured data or a pile of thresholds, mentions nemalite, `nematic_fn`, `.nemalite/` or `nemalite.lock`, or when a build fails with "has no frozen weights".
---

Nemalite turns a declared function into a network of a few hundred bytes. In a normal build it is an ordinary function: no client, no `await`, no error to handle. Training only happens in builds with the `tune` feature, through `cargo nemalite`.

`nemalite` on crates.io is an unrelated project. Always depend on `https://github.com/kamilrybacki/nemalite`.

## Before you start

Check that a network is the right tool, and say so if it isn't.

- The input has to fit into a few numbers and flags. Short texts work after hashing their words, long texts and images don't.
- Someone has to know the right answer for a given input, even if they can't write down the rule. If you can write the rule in a few lines, write those lines instead.
- Nobody may need a reason for each answer. Don't use it to decide about people's money, health, access or jobs.

Then find out what you can't guess, from the code first and by asking second: where the line is between the answers, and what must never happen. The first goes into the behavior and the eval cases, the second becomes a law.

## 1. Set up the package, once

Skip this if `cargo nemalite status` works. Otherwise merge the files in `assets/` into the package:

- `Cargo.toml`: the dependencies, the `tune` feature and the `nemalite` binary. If the package has other binaries, also set `default-run`, or `cargo run` no longer knows which one to start.
- `build.rs`: add its line to an existing build script.
- `config.toml` goes to `.cargo/config.toml` and gives you `cargo nemalite`.
- `nemalite.rs` goes to `src/bin/nemalite.rs`. Every nematic function has to be listed there.

The functions have to live in a library target, because the command is a binary of its own and can't import from `main.rs`. If there is no `src/lib.rs`, create one and move the function's module there.

## 2. Declare the function

Start from `assets/health.rs`. Its rule is simpler than one you would need a network for, which keeps the file short. Read `references/examples.md` for functions that return a number or pick one of several options, and `references/advanced.md` for answers with an "unsure" and for text.

- Write the behavior so that a stranger could label inputs with it. It has to name every threshold that the eval cases rely on.
- Give every number the range it really has. Values outside are clamped.
- Write 5 to 15 eval cases. Put most of them close to the line, on both sides, because that is where networks slip. Take the expected answers from the user or the existing code, not from your own guess.
- Turn everything that must never happen into a law (`references/laws.md`). A law is proven for all inputs, while a case only covers one. Laws work for functions that return flags.
- If some mistakes are worse than others, or the user names a number such as "at most 1% missed", state it as a goal (`references/goals.md`). Ask what a miss and a false alarm cost, don't make that up. A limit has to be 95% sure, and "at most 1%" takes at least 299 labels that deserve a yes. Only write `.on_average()` if the user agrees that it may be exceeded now and then. Read the line about wrong answers that `freeze` prints, and tell the user what the goals cost.
- Don't name the file after the function. In tuning builds the function is also a module, and the two would clash.

## 3. Label

`cargo nemalite sample <function> -n 150 > sample.csv` prints inputs with an empty answer. Rows that a law decides are filled in already. Someone has to fill in the rest. In this order of preference:

1. **Decisions that already exist**: a log, a table, an old service, the code you are about to replace. Write a small script that fills in the column.
2. **People** who make this decision today.
3. **A language model**: `cargo nemalite ask <function>`, if the package enables `compiler/openai` and the user agrees that the inputs go to that server. It costs tokens.
4. **You**, going by the behavior, row by row. Tell the user that these labels are your judgement. If you catch yourself applying a fixed formula, stop and suggest writing that formula as code.

Record them with `cargo nemalite label <function> sample.csv`. Say so if they are facts and not opinions: `--by metric` for outcomes that were recorded or measured, `--by person` for what people have said about real inputs. Nemalite trusts facts more, and it learns a lot more from them. Then `hidden = auto` in the declaration is usually the best choice. The same input may come up several times with different outcomes, but only with `--by metric`. Labels from production can contain private data and end up in the repository, so ask before you use them. If several labels are about the same customer, server or machine, name it in a column `from`. Otherwise limits look better than they are, see [goals](references/goals.md).

## 4. Freeze

`cargo nemalite freeze <function>` trains, proves the laws and stores the weights. It takes well under a second for a few hundred labels, or some seconds if they are facts. If it refuses, it prints the failing cases:

- Label more inputs around them: `cargo nemalite sample <function> --near-failures -n 60`, then `label` and `freeze` again. Two or three rounds are normal.
- Still the same case? Check whether the labels nearby agree with it. Often the behavior and the case mean different things.
- No case fails but a law can't be proven? Look for eval cases that contradict it. If there are none, write `hidden = auto`: then a law is built into the network and always holds.
- Many cases fail in different places? Write `hidden = auto` in the declaration, so that the network finds its own size, then label and freeze. Freezing then takes seconds, not milliseconds. Changing the declaration starts with an empty set of labels, so keep the CSV files until you are done.

Never delete a case, move a threshold or drop a law to get past this step. They are what the user asked for, and the refusal is the answer. If it can't be done, say which case fails and what the options are.

## 5. Use it and hand it over

1. Call the function where the old decision was made. Keep the old code path until the user has seen the comparison.
2. Compare with whatever decided before, on inputs that were not labelled, and report how often they differ. Passing the eval cases alone says little.
3. Run `cargo nemalite check`, `cargo test` and a normal `cargo build`. Suggest `cargo nemalite check` for CI.
4. Commit `.nemalite/`, `nemalite.lock` and the declaration together. Never edit files in `.nemalite/artifacts/` or the lock file by hand.

Tell the user where the labels came from, how many there are, which laws are proven and what the comparison showed. If Lean is installed, `cargo nemalite prove` adds a proof that doesn't rely on Nemalite.

## 6. Learn from what became of it

If the program finds out later whether an answer was right, or what it cost, let it say so (`references/feedback.md`): `f::decide(input)` in place of `f(input)`, with the feature `feedback` of `nemalite` and a `FileLog`. Ask the user first, because the log contains live inputs. Then `cargo nemalite learn <function> <log>`, and `freeze`.

- Only use `explore` if the user agrees that some answers are wrong on purpose, and after everything that must never happen is a law.
- If you label open decisions yourself, record them with `label --by judge`, never `--by person`. Go by the behavior and don't look at what the function said.
- `learn` prints how often the function is right out there. Tell the user, also if it's worse than on the eval cases.

If the program should learn where it runs, without anybody training it, use `compiler::learn_in(folder)` (`references/self-learning.md`). Say plainly what that means: weights that nobody has reviewed, and a folder with live inputs. State the laws first.

## When something changes later

| Change | What to do |
|---|---|
| Behavior, types, name, `hidden`, or the list of suites, laws or goals | The build asks for new weights. Label again, or pass the old `.nemalite/labels/<hash>.csv` to `label` if its answers still apply. Then remove the files of the old hash |
| Cases inside a suite, or the content of a law or goal | The build doesn't notice. Run `cargo nemalite check`, then `freeze` if it fails |
| The world: the behavior no longer describes what is right | Change the behavior if you can say how. If all you have are decisions that went wrong, use step 6 |
| A wrong label | Put the row with the right answer into a CSV, `label` it, `freeze` |
| Weights and labels should be secret | Seal the function: https://kamilrybacki.github.io/nemalite/#sealed. The user makes and keeps the key, so don't print it or write it into a file |

`cargo nemalite status --json` lists every function with its inputs, labels, state and next step. `cargo nemalite call <function> <values>` tries one input. If a program runs in shadow mode with `record_progress`, `cargo nemalite watch --json` tells how its learning is going.
