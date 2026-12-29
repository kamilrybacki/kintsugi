# Limits

Nemalite is a proof of concept. You're most likely to run into these.

**Text needs preparation.** Features are numbers and flags. For short texts you can [hash the words](advanced.md#read-short-texts). Anything longer needs an embedding.

**Editing a suite or a law doesn't invalidate weights.** Nemalite only tracks their names. Add the unit test from the [quickstart](quickstart.md) or [rebuild the weights in CI](advanced.md#catch-stale-weights-in-ci) and you'll notice.

**A small suite is easy to pass.** The network on the start page passes all six cases after 40 tickets and still gets 5% of random ones wrong. Add cases close to your thresholds, where it's most likely to slip.

**The network in shadow mode forgets.** It practises on the latest 4,096 inputs. If one kind stops coming in, it gets worse at that kind. Frozen weights don't have this problem as long as your eval cases cover it. See [shadow mode](shadow-mode.md#watch-it-learn).

**Many columns and few rows are not its strength.** With 34 columns and 351 rows, it was wrong for 13.1% and a random forest for 9.1%. See [Compared with others](compared.md).

**Labels are only as good as the description.** One language model has been measured, and it was perfect where the description says exactly where the line is. Where it doesn't, [its answers changed](feedback.md#a-language-model-as-judge) with what it was told. The judge in the comparison of [feedback](feedback.md#why-a-few-answers-are-enough) is made up.

**Declarations need module level.** `#[nematic_fn]` doesn't work inside another function.

**It's not on crates.io.** The `nemalite` crate there is an unrelated project, so use the Git dependency.

## License

[MIT](https://github.com/kamilrybacki/nemalite/blob/main/LICENSE).
