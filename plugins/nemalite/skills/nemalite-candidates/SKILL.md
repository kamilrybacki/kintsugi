---
name: nemalite-candidates
description: Look through a Rust codebase for decisions that a Nemalite nematic function could take over, such as LLM calls on structured data, slow or remote classifiers and long chains of thresholds. Use it when someone asks where Nemalite or a small local model would help, or wants to cut the cost or latency of model calls. It only reports. To build one, use the `nemalite` skill.
---

Find the places where a small network would clearly be better than what is there now. An empty list is a good result. Don't change any code.

Search for:

- calls to language models or remote classifiers whose answer is parsed into a bool, an enum or a number
- chains of conditions with magic numbers, especially ones that keep growing in the history
- scores with hand-tuned weights
- rules that people override by hand, because the overrides are labels

For each one, look at the callers and the history before you judge it. Drop it if one of these is true:

- The input is free text of more than a sentence or two, an image or a sound.
- The rule fits into a few lines and nobody complains about it. It should stay code.
- It decides about money, health, access or jobs, or someone may ask for the reason.
- It has to be exact: parsing, permissions, billing, protocol logic.
- It runs rarely and nobody waits for it. Then the current solution is cheaper to keep.
- Nobody could say what the right answer is for a given input.

Report the three best at most, strongest first:

| Column | Content |
|---|---|
| Where | file and line, and how often it runs, if you can tell |
| Today | what decides now, and what that costs in time, money or upkeep. Mark estimates as such |
| Inputs | the numbers and flags it would get, with their ranges |
| Labels | where right answers would come from |
| Laws | what must never happen |
| Doubt | the strongest reason not to do it |

Finish with a sentence on which one you would try first and why, or on why none is worth it.
