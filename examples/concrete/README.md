# Concrete

Tells from the mix and the age of concrete whether it has reached 30 MPa. The network takes up 212 bytes. If it isn't
sure, the advice is to crush a sample.

```sh
cargo run --release -p concrete
```

```text
days  ordinary mix      rich mix
    3  0.01 Weak         0.15 TestIt
    7  0.02 Weak         0.73 TestIt
   14  0.04 Weak         0.97 Strong
   28  0.13 TestIt       1.00 Strong
   90  0.76 TestIt       1.00 Strong
```

(Some of the rows.)

## How well it does

It learned from laboratory tests, 70% of the mixes in the data. These are the other mixes. Abrams' law has said since
1918 that strength depends on water and cement. Here it's fitted to the same tests, with slag, fly ash and age added:

| Decided by | Right, of 308 | Weak called strong | Strong called weak |
|---|---|---|---|
| "Wait 28 days" | 229 | 55 | 24 |
| Abrams' law, fitted | 266 | 15 | 27 |
| **Network** | **280** | 15 | 13 |

The network is sure about 207 of them and right on 200 of those. The other 101 are samples to crush.

Concrete younger than three days is never called strong. That's a line of ordinary code in [`mix.rs`](src/mix.rs),
because there were only two tests that young to learn from.

This is an example, not a way to decide when to remove formwork.

## Train it again

```sh
examples/concrete/teach.sh
```

The 1030 tests were published by I-Cheng Yeh in "Modeling of strength of high-performance concrete using artificial
neural networks" (1998) and come from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength), licensed
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `.nemalite/labels/` contains 70% of the mixes and whether
they reached 30 MPa.
