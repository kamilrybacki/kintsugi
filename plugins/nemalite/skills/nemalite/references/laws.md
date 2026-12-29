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
- Proofs get harder with every feature, and so does keeping the law. If it doesn't work out, `freeze()` tells you which law it was. On [public tables](https://kamilrybacki.github.io/nemalite/md/compared.md#keeping-a-rule) with 10 to 100 inputs, it refused 23 of 26 laws. For a simple rule, an `if` in front of the function does the same there.
