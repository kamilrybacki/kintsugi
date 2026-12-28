# Next to a large model

Your hand is off the hot stove before your brain knows about it. The brain isn't too stupid for that decision, it's too far away. The spinal cord takes it, with a few nerves, and the brain gets to hear about it later.

Large networks are in the same position. They can answer nearly any question, and that is the wrong tool for one question with two answers that comes up all day.

## Why not one large network

- **It can be checked as a whole.** Showing that a network keeps a rule for every input is [an NP-complete problem](https://arxiv.org/abs/1702.01135). It gets hopeless with size, and it's a matter of microseconds for 16 neurons. That matters more than it seems. Of 200 small networks, 191 passed all tests, and 19 of those broke a rule for an input nobody had thought of.
- **It's there right away.** A call takes about 35 nanoseconds and stays in your process. You can afford it at every request, every tool call or every token.
- **It learns one thing.** Teaching a large model something new [can cost it what it knew before](https://arxiv.org/abs/2308.08747). Here the large model isn't touched. If the lesson was a bad one, you put a few hundred bytes back.
- **You can read what it was taught.** The labels are a table in your repository, and the same table gives the same bytes. A change in behaviour is a diff.
- **Nobody can talk it into anything.** It sees numbers and flags, never the text. An order that is hidden in a text is a few counts to it.

## What a large network is for

Everything else. A nematic function doesn't read a long text, knows nothing about the world and can't explain itself. It isn't a small language model. It's one decision that somebody has already understood well enough to say what goes in and what should come out.

## Four places for a reflex

**Before the model: is it needed at all?** Let the function answer what it's sure about and pass the rest on. With tickets, [a third answer for "not sure"](advanced.md#ask-the-model-only-when-unsure) left 8.4% of them for the model, and none of the others was wrong. Asking cheaper models first is [an old trick](https://arxiv.org/abs/2305.05176), and it doesn't get much cheaper than this.

**In front of it: what does it get to read?** [Splicedock](https://github.com/kamilrybacki/splicedock) shows reviewers which passage of an MCP server looks like a hidden order. A network with 43 weights goes through all passages, up to 3,346 of them for one server, and picks forty. Only those are read by a language model. On 485 poisoned descriptions by authors that neither had learned from, the network alone marks 48%, both together 74%, with one false alarm in a hundred tools.

**Around it: what must never get in or out?** [sito](https://github.com/kamilrybacki/sito) takes passwords and keys out of everything that an agent reads. Most of that is fixed rules. The network decides about the strings that no rule knows.

**Inside of it: is something going wrong right now?** In [odruch](https://github.com/kamilrybacki/odruch), a gate with 580 bytes reads the state of a small language model at every token. If somebody has slipped an order into a text and the model starts to follow it, the gate pushes back. After three lessons the model repeats 17 of 120 planted lies instead of 80. In plain chats it doesn't change a single answer out of 60. If you push all the time, without a gate, all 60 change.

## When it isn't worth it

If the large model is asked ten times a day, ask it. If the input is a text and no counts come to mind that would tell the answers apart, a small network won't find any either. And if you can write the rule in five lines, that's still the best network of all.
