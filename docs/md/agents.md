# Coding agents

Kintsugi suits coding agents, because every step is a command that says what went wrong and what to do next. The repository comes with skills that teach an agent the rest.

## Install the skills

In Claude Code:

```text
/plugin install kintsugi --marketplace kamilrybacki/kintsugi
```

In Codex, Cursor and other agents that read `SKILL.md` files:

```sh
npx skills add kamilrybacki/kintsugi
```

| Skill | What it does |
|---|---|
| `kintsugi` | adds or changes a neural function, from the declaration to the commit |
| `kintsugi-candidates` | looks for decisions in your code that a network could take over, and says so if there are none |
| `kintsugi-review` | reviews changes to functions, labels and weights |

## Ask for it

- "decisions.csv has what our operators decided. Replace the model call in alerting.rs with a neural function."
- "Where in this repository would Kintsugi save us model calls?"
- "Review the Kintsugi changes on this branch."

## What the skills insist on

- Eval cases and laws stay as they are, even if a function doesn't pass. The agent reports the failing case instead.
- Labels come from real decisions if there are any. If the agent labels inputs itself, it has to tell you.
- A rule that fits into a few lines stays code.
- Networks don't decide about people's money, health, access or jobs.

CI runs the steps of the `kintsugi` skill in an empty project. How well a particular agent follows it hasn't been measured. The repository has [test cases](https://github.com/kamilrybacki/kintsugi/tree/main/plugins/kintsugi/evals) for that, which you can run with `claude plugin eval`.

## Read the documentation as Markdown

[llms.txt](https://kamilrybacki.github.io/kintsugi/llms.txt) lists every page of this website as a Markdown file, and [llms-full.txt](https://kamilrybacki.github.io/kintsugi/llms-full.txt) has all of them in one.

## Tell agents about your functions

If your repository has an `AGENTS.md` or `CLAUDE.md`, add this:

```md
Functions with `#[neural_fn]` are small neural networks.

- Run `cargo kintsugi status` before you change one.
- Run `cargo kintsugi check` afterwards.
- Don't edit `.seams/artifacts/` or `kintsugi.lock` by hand.
- Don't remove eval cases or laws to make a function pass.
```
