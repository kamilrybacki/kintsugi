# Sealed weights

Everything in `.nemalite/` can be read by anybody who has your repository, and the weights by anybody who has your program. If they shouldn't, seal the function. Its weights and labels are then only stored encrypted.

## Seal a function

Add the feature `sealed` to both crates, and the word to the declaration:

```toml
[dependencies]
nemalite = { git = "https://github.com/kamilrybacki/nemalite", features = ["sealed"] }
compiler = { git = "https://github.com/kamilrybacki/nemalite", features = ["cli", "sealed"], optional = true }
```

```rust
#[nematic_fn(
    behavior = "Decides whether an operator should look at a host.",
    eval_suite = [clear_cases],
    sealed
)]
pub fn needs_attention(health: Health) -> bool;
```

Make a key, keep it where you keep other secrets, and freeze again:

```sh
export NEMALITE_KEY=$(cargo nemalite key)
cargo nemalite freeze
```

`.nemalite/` now has `.sealed` files in place of the readable ones. What you committed before stays in the history of your repository. If that matters, take it out of there, or start with new labels.

**If you lose the key, the weights and labels are gone.** Nobody can bring them back.

## Give your program the key

Unlock the function when your program starts. Then a missing or wrong key is an error that you can handle:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    needs_attention::unlock()?;
    // from here on it's an ordinary function
    Ok(())
}
```

Without that, the first call does it, and panics if it can't.

The key comes from `NEMALITE_KEY`. To get it from somewhere else, such as a vault, hand it over before anything else:

```rust
nemalite::sealed::set_key(text.parse()?)?;
```

Unlocking took 84 µs for a network of 372 bytes. It happens once, and calls are as fast as before.

## Work with labels that you can't read

| Command | What it does |
|---|---|
| `cargo nemalite labels f > labels.csv` | writes them down for you, don't commit that file |
| `cargo nemalite label f labels.csv` | adds to them or changes them, as always |
| `cargo nemalite label f labels.csv --replace` | also forgets those that you've deleted from the table |

`check` needs the key too. In CI, put it into a secret.

`prove` has Lean check the proof, but doesn't keep it. The proof contains the weights.

## How it's done

- **The cipher is XChaCha20-Poly1305,** from a [library that has been audited](https://github.com/RustCrypto/AEADs/tree/master/chacha20poly1305). It also notices changes, so your program refuses a file that somebody has changed or replaced without the key.
- **The key also changes the training.** Otherwise anybody with your labels could make the same weights again, because [the same labels give the same bytes](how-it-works.md#same-labels-same-bytes). That's still true, but now it takes the same key as well.
- **Your key is never used directly.** Weights, labels and the training each get one that is derived from it.

## What it can't protect

- **The source code.** Description, eval cases and laws are in there. Somebody who can read them can teach a similar network. So can somebody who has your labels, even if it won't be byte for byte the same.
- **A few facts.** The number of labels, neurons and laws stays readable in `nemalite.lock`, and so do the results for your [goals](goals.md).
- **A program on somebody else's computer.** To work, it needs the key and the weights in memory. Whoever owns the computer can get them out. Sealing makes that harder, but not impossible.
- **What the function does.** On your own server nobody sees the weights, but people see the answers, and those are enough to copy a small network.

We tried the last one. A copy of `needs_attention` from the [command line](cli.md) page learned from the answers to random questions, plain yes or no, five times each:

| Questions | Same answer as the original |
|---|---|
| 100 | 98.3% |
| 1,000 | 99.5% |
| 10,000 | 99.7% |

A limit on how much one caller can ask helps if a function is more complicated than this one. A simple rule can't be kept secret from people who may use it.
