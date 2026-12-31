---
name: nemalite-review
description: Review a change that touches Nemalite nematic functions, meaning `#[nematic_fn]` declarations, eval suites, laws, or files in `.nemalite/` and `nemalite.lock`. Use it for pull requests and local diffs with such files, because the weights are binary and a normal review can't tell whether they fit the rest of the change.
---

The weights in `.nemalite/artifacts/` can't be read, so review what they are made from and let the tool confirm the rest.

1. Get the complete diff. Sort it into declarations, eval suites, laws, labels, artifacts and call sites. If artifacts changed and nothing else did, that is the first finding.
2. Run `cargo nemalite check --json` on the head of the change. It trains again from the recorded labels and fails if they are missing, if the committed weights are different, if a case fails or if a law isn't proven. If it can't run, say so and don't guess.
3. Look at what it can't judge:
   - **Weakened requirements.** Were eval cases removed or their answers changed? Were laws dropped or their conditions narrowed? Each needs a reason in the change. This is how a function that didn't pass gets through.
   - **Labels.** `git diff` shows `.nemalite/labels/*.csv` row by row. Do changed answers agree with the behavior? Are there names, addresses or other data that doesn't belong in a repository?
   - **The behavior.** Does it name every threshold the cases rely on? Does it still say the same as the code around the call?
   - **Coverage.** Are there cases on both sides of each threshold? Is there something that must never happen and isn't a law?
   - **`--without-labels` in CI.** Then nothing compares the weights with their labels. Ask why the labels can't be in the repository.
   - **Features.** `cargo tree --edges features` for the production package must not list `online-tuning`.
4. Report findings by severity with file and line, then what you ran and its result. Keep "the check passed" apart from "the function is good": the check only knows the cases and laws it was given.

Don't freeze or edit anything during a review.
