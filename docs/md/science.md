# Atoms and concrete

Two small programs, one from physics and one from engineering. Both compare the network with rules that people already use.

## Physics: when does a crystal melt?

[examples/melting](https://github.com/kamilrybacki/nemalite/tree/main/examples/melting) simulates 500 atoms and heats them. For every atom, a network of 308 bytes says whether it still belongs to the crystal. This box has 256 of them, seen from the front:

[It moves on the website](https://kamilrybacki.github.io/nemalite/#science)

The whole example runs in a terminal:

```sh
cargo run --release -p melting
```

```text
temperature  atoms in the crystal
       0.80  #########################################          82%
       0.96  ######################################             77%
       1.12  ################################                   64%
       1.28  ######################                             45%
       1.44  ##################                                 36%
       1.60  #####                                              11%
       1.76  ##                                                 4%
```

Atoms in a warm crystal jitter so much that their surroundings look a lot like a liquid. The network sees six numbers about the nearest neighbours:

```rust
#[nematic_fn(
    behavior = "Whether an atom belongs to a crystal rather than to a liquid, \
                judging by the distances and angles of its nearest neighbours.",
    eval_suite = [textbook],
    always = [lonely_atoms_are_no_crystal],
    hidden = 8
)]
pub fn in_crystal(surroundings: Surroundings) -> bool;

/// A crystal without neighbours is no crystal.
fn lonely_atoms_are_no_crystal() -> Law<bool> {
    Law::when(at_most("close", 6.0)).returns(false)
}
```

It learned from simulated crystals and liquids of the same density and temperature. These are new simulations at four other temperatures. Every simple rule is a threshold on one number, chosen on the same data:

| Decided by | 0.65 | 0.75 | 0.90 | 1.05 |
|---|---|---|---|---|
| Number of close neighbours | 57.5% | 55.9% | 54.8% | 52.1% |
| Gap after the twelfth neighbour | 71.5% | 69.0% | 63.6% | 61.9% |
| Odd angles | 88.0% | 85.3% | 80.8% | 77.4% |
| Opposite neighbours | 89.6% | 86.0% | 82.2% | 77.7% |
| **Network** | **90.8%** | **89.2%** | **85.4%** | **81.6%** |

## Engineering: is the concrete strong enough?

[examples/concrete](https://github.com/kamilrybacki/nemalite/tree/main/examples/concrete) tells from the mix and the age whether concrete has reached 30 MPa. The network takes up 212 bytes and learned from laboratory tests published by [I-Cheng Yeh](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength).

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

It has three answers. If the network isn't sure, somebody should crush a sample:

```rust
pub fn advice(mix: Mix) -> Advice {
    // Nobody should rely on concrete this young, whatever the network thinks.
    if mix.days < 3.0 {
        return Advice::Weak;
    }
    match strong_enough(mix).0 {
        0.9.. => Advice::Strong,
        ..=0.1 => Advice::Weak,
        _ => Advice::TestIt,
    }
}
```

On 308 tests of mixes it hadn't seen, compared with a formula from 1918 that was fitted to the same data:

| Decided by | Right, of 308 | Weak called strong | Strong called weak |
|---|---|---|---|
| "Wait 28 days" | 229 | 55 | 24 |
| Abrams' law, fitted | 266 | 15 | 27 |
| **Network** | **280** | 15 | 13 |

Where the network is sure, it's right on 200 of 207. It's still an example, not a way to decide when to remove formwork.

## Where it didn't help

We also tried the jet engines that NASA [simulated](https://github.com/hankroark/Turbofan-Engine-Degradation) for research on maintenance (FD001). The question was whether an engine fails within 30 flights. A threshold on a single pressure sensor, chosen on the training data, was right for 90 of 100 engines. Small networks were right for 89 to 91. So there's no example with jet engines.
