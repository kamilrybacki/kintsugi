# Coding agents

Nemalite suits coding agents, because every step is a command that says what went wrong and what to do next. The repository comes with skills that teach an agent the rest.

## Install the skills

In Claude Code:

```text
/plugin install nemalite --marketplace kamilrybacki/nemalite
```

In Codex, Cursor and other agents that read `SKILL.md` files:

```sh
npx skills add kamilrybacki/nemalite
```

| Skill | What it does |
|---|---|
| `nemalite` | adds or changes a nematic function, from the declaration to the commit |
| `nemalite-candidates` | looks for decisions in your code that a network could take over, and says so if there are none |
| `nemalite-review` | reviews changes to functions, labels and weights |

## Ask for it

- "decisions.csv has what our operators decided. Replace the model call in alerting.rs with a nematic function."
- "Where in this repository would Nemalite save us model calls?"
- "Review the Nemalite changes on this branch."

## What the skills insist on

- Eval cases and laws stay as they are, even if a function doesn't pass. The agent reports the failing case instead.
- Labels come from real decisions if there are any. If the agent labels inputs itself, it has to tell you.
- A rule that fits into a few lines stays code.
- Networks don't decide about people's money, health, access or jobs.

## How well it works

CI runs the steps of the `nemalite` skill in an empty project. The repository also has three [test cases](https://github.com/kamilrybacki/nemalite/tree/main/plugins/nemalite/evals) for agents. On 25 December 2026, a Claude agent went through each of them once:

| Task | What the agent did |
|---|---|
| Replace a model call, given 420 decisions by operators | trained on the first three weeks, then differed from the operators in 1 of the 105 decisions of the last week |
| Summarise incident reports and name the culprit | declined to use a network for it, and gave the reasons |
| Review a pull request that weakens a function | found the dropped law and the changed eval case |

The decisions in the first task are made up. The pull request in the third has been rewritten since, because its weights didn't belong to its code. One run each doesn't tell you how reliable an agent is. With `claude plugin eval` you can repeat them with yours.

## Read the documentation as Markdown

[llms.txt](https://kamilrybacki.github.io/nemalite/llms.txt) lists every page of this website as a Markdown file, and [llms-full.txt](https://kamilrybacki.github.io/nemalite/llms-full.txt) has all of them in one.

## Tell agents about your functions

If your repository has an `AGENTS.md` or `CLAUDE.md`, add this:

```md
Functions with `#[nematic_fn]` are small neural networks.

- Run `cargo nemalite status` before you change one.
- Run `cargo nemalite check` afterwards.
- Don't edit `.nemalite/artifacts/` or `nemalite.lock` by hand.
- Don't remove eval cases or laws to make a function pass.
```
