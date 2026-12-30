<!-- Generated from docs/source/content.md, see https://kamilrybacki.github.io/nemalite/#laws -->

# Laws

Eval cases check the inputs you thought of. A law covers all of them.

```rust
use nemalite::law::{Law, at_least, is, is_not};

fn never_for_billing() -> Law<bool> {
    Law::when(is("is_billing")).returns(false)
}

fn always_when_everything_fails() -> Law<bool> {
    Law::when(at_least("error_rate", 80.0))
        .and(is_not("is_billing"))
        .returns(true)
}
```

List them under `always` in the declaration.

## Why eval cases aren't enough

For this page, 200 networks were trained on 200 labelled tickets each. 191 of them passed every eval case. 19 of those 191 still called some billing ticket urgent.

With the law in place, 196 of the 200 could be frozen, each with a proof. The other four were refused.

## How a proof works

The network is small enough to reason about as a whole. Nemalite computes the highest score it could give to any billing ticket. If that's still below the threshold, the law holds. If it can't tell, it cuts the range of inputs in half and looks at both parts again.

If you'd rather not rely on Nemalite alone, let [Lean](https://kamilrybacki.github.io/nemalite/md/lean.md) check the proof as well.

The calculation includes the rounding errors of the code that ships. The slowest proof in the experiment above took 0.05 ms.

## A law that is built in

Learning a law from examples is hard if there are many inputs, because it has to hold for combinations that nobody has ever seen. With `hidden = auto`, a network doesn't have to. If it hasn't learned a law by itself, it gets a neuron more, a guard:

- It's 1 where the law applies, down to the last bit, and 0 everywhere else.
- It speaks louder than all other neurons together can. How loud that is follows from the same calculation as the proof. So the proof is certain to succeed.
- Next to the edge there is a narrow strip where it already has a little to say, half as wide as the way to the closest label and at most 1% of what the labels span.

On [public tables](https://kamilrybacki.github.io/nemalite/md/compared.md#keeping-a-rule) with up to 100 inputs, networks without guards refused 23 of 26 laws. With them, none of these was refused, and none of 62 others. A network with a fixed number of neurons has no room for a guard, so it still learns laws from examples.

## Conditions

| Condition | Holds when |
|---|---|
| `is("flag")` | the flag is set |
| `is_not("flag")` | the flag isn't set |
| `at_least("number", x)` | the value is `x` or more |
| `at_most("number", x)` | the value is `x` or less |

Chain them with `.and(..)`. Numbers are in natural units, the way you declared them.

## When teacher and law disagree

The law wins. If a teacher calls a billing ticket urgent, the label is corrected before training. An eval case that contradicts a law is an error, because one of the two must be a mistake.

## What laws can't do

- They only work for functions that return flags: `bool`, or an enum with one flag per option.
- A `Feature::real` has no declared range, so a law has to give both `at_least` and `at_most` for it.
- For a network with a fixed number of neurons, keeping a law gets harder with every input, and so does the proof. If it doesn't work out, `freeze()` tells you which law it was. With `hidden = auto`, laws are [built in](laws.md#a-law-that-is-built-in).
