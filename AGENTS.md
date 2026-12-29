# Working on Nemalite

This file is for agents and people who change Nemalite itself. To use Nemalite in another project, read
the [skill](plugins/nemalite/skills/nemalite/SKILL.md) instead.

## Where things are

| Path | What it is |
|---|---|
| `lib/` | crate `nemalite`, the only thing that ends up in production binaries |
| `macros/` | `#[nematic_fn]` |
| `compiler/` | training, proofs, teachers and the command line. A development tool |
| `examples/` | small programs for the README, and packages of their own: `worm/`, `receipts/`, `melting/`, `concrete/`, `balance/`. `notebooks/` has a Jupyter notebook in Rust |
| `bench/` | the comparison with other methods, and [its rules](bench/README.md) |
| `docs/source/` | everything the website is made of |
| `plugins/nemalite/` | skills for coding agents, their templates and test cases |

`compiler/` is layered. `domain` is plain data without I/O. `services` do the work and only know the traits
in `ports`. `adapters` implement those traits. `lib` never depends on `compiler`. If it needs something from
there, it goes through the `TuningBackend` trait.

## What has to stay true

- **`lib` has no runtime dependencies** by default, and `unsafe` is forbidden in the workspace.
- **Training is reproducible.** The same labels give the same bytes on every platform, including
  WebAssembly. That is why there is no `powi`, `exp` or `ln` from the system in training, no hash map
  whose order matters, no threads and no clock. `compile_from_scratch.rs` and
  `docs/source/playground/check.mjs` pin checksums. If one changes, everybody's `cargo nemalite check`
  fails, so say it in the commit.
- **The order of additions is part of the result.** `packed.rs`, which answers, has to give the same bits as
  `mlp.rs`, and `lanes.rs`, which trains, those that are pinned in `simple_mlp_trainer.rs`. Make them as
  fast as you like, as long as that stays true.
- **The spec hash is part of the file format.** Changing what goes into it orphans everybody's weights.
- **Whoever knows better wins.** A label by a person beats feedback, that beats a metric, that beats a
  judge, and that beats a teacher. No command and no learner may turn that around, and neither may the
  network that learns while a program runs. How much facts count
  next to opinions is measured, never set by hand.
- **Nothing is forgotten without evidence.** What no longer holds is left out, never deleted, and only if the
  program says how most of its decisions went. What a person has labelled always holds.
- **The streams and tables in `exam` are for measuring.** Improve how it learns on those in `tune`. The results in
  `bench/results/` are published as they come out, and `bench/report.py` writes everything that is made of them.
- **`feedback` is for production.** It has no dependencies, can't train, and a decision never fails or
  waits because of what is said about it. `explore` never goes against a law.
- **A proof is about the shipped code.** Bounds in `BoundProver` include 32-bit rounding. When in doubt
  they have to be too careful, never too optimistic.
- **Errors say what to do next**, in the macro, in `freeze()` and on the command line.

## Checks

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo test --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p nemalite -p macros -p compiler --all-features
```

Both feature sets matter, because tuning code doesn't exist without its feature. Some more, if you touched
the part in question:

| Part | Command |
|---|---|
| `adapters/lean/` | `cargo test -p compiler -- --ignored lean`, needs `lean` |
| the skill or its templates | `plugins/nemalite/tests/lifecycle.sh` |
| the playground | see `docs/source/playground/src/lib.rs` |

## Documentation

Edit `docs/source/content.md` and `docs/source/template.html`, then run `python3 docs/source/build.py`. It
writes `docs/index.html`, `docs/md/`, `docs/llms.txt`, `docs/llms-full.txt` and the skill's `references/`, so
don't edit those. Code on the website comes from `docs/source/example/`, where it can be compiled. Numbers
on the website were measured. If you can't measure one, leave it out.

The figures that move are in `docs/source/live.html` (what they consist of) and `docs/source/live.js` (how they are
drawn). What happens in them is Rust: `docs/source/playground` runs the examples in the browser. So a figure never shows
anything that the example doesn't do. After a change of an example that is on the page, or of its weights, build
`docs/playground.wasm` again. The website loads nothing from elsewhere, its typefaces are in `docs/fonts/`.

## Commits

`type: what it does`, with `feat`, `fix`, `docs`, `ci`, `test`, `refactor` or `chore`, and `!` if existing
code or weights stop working.
