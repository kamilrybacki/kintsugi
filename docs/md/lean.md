# Lean proofs

Nemalite proves laws with its own code, and that code could have a bug. [Lean](https://lean-lang.org) is a proof assistant with a small kernel that has to accept every single step. Nemalite can write a network down for Lean and have its laws proven a second time.

```rust
use compiler::{adapters::*, domain::Task, ports::ArtifactStore};
use triage::is_urgent;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let declared = is_urgent::unfreeze().task();
    let task = Task::new(declared.spec, declared.eval_suite, declared.laws)?;
    let store = FsArtifactStore::new();
    let weights = store.load(&task.spec)?.ok_or("not frozen yet")?;

    let proof = LeanProver::export(&task, &weights)?;
    LeanProver::default().check(&proof)?;

    println!("{}", store.save_proof(&task.spec, &proof)?.display());
    Ok(())
}
```

With the [command line](cli.md) set up, `cargo nemalite prove` does the same. Both need [Lean](https://lean-lang.org/install/) on your `PATH`, and a network with one hidden layer that sees its inputs as they are. So give `hidden` a number. Nothing changes for the code that calls `is_urgent`.

## What gets proven

For the ticket function, the file contains this theorem:

```lean
theorem law_1 (error_rate affected_users mentions_outage is_billing : Rat)
    (h₁ : 1 / 2 < is_billing) :
    network.Answers [error_rate, affected_users, mentions_outage, is_billing] [false]
```

If the billing flag is set, the answer is no, whatever the other three inputs are. You can [open the whole file in the Lean editor](https://live.lean-lang.org/#url=https://raw.githubusercontent.com/kamilrybacki/nemalite/main/docs/source/example/.nemalite/proofs/644e7519765e0631.lean) and watch it being checked. `Rat` stands for all fractions, so that covers every finite number an `f32` can hold.

## How it works

Nemalite looks for the proof, and Lean only has to check it. The file brings everything along: the weights as exact fractions, a checker written in Lean, and a proof that the checker is right. It doesn't need Mathlib.

For the ticket function that makes 25 KB, and Lean is done in 3 seconds. The last line of the output lists what the theorem rests on. These are the three standard axioms of Lean:

```text
'is_urgent.law_1' depends on axioms: [propext, Classical.choice, Quot.sound]
```

As a test, 100 networks learned the phases of water in the [playground](https://kamilrybacki.github.io/nemalite/#playground), each from other random examples, some of them wrong. Lean accepted all 100 proofs. If someone changes the weights in the file so that the law no longer holds, Lean refuses it.

## Make it a requirement

`LeanProver` fits wherever `BoundProver` does. With this, nothing is frozen unless Lean agrees:

```rust
let service = CompilationService {
    prover: LeanProver::default(),
    // the rest as before
};
```

Expect about two seconds per law instead of microseconds.

## Check it in CI

`save_proof` puts the file into `.nemalite/proofs/`. Commit it, and anyone can check it without Rust or Nemalite:

```sh
lean .nemalite/proofs/*.lean
```

## What Lean doesn't check

- **Rounding.** The theorem still holds if every neuron is a little off, and the file says by how much. That the 32-bit code stays within this tolerance is calculated by Nemalite and compared with real results in a test.
- **The copy.** Nemalite writes the weights into the file. It copies them exactly, but you have to take its word for it.
- **NaN.** It isn't a number, so the theorem says nothing about it.
