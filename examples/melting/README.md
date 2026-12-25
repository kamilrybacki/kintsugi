# Melting

Heats a crystal of 500 atoms until it melts. For every atom, a network of 308 bytes says whether it still belongs to
the crystal. The simulation is ordinary molecular dynamics (Lennard-Jones atoms) in [`atoms.rs`](src/atoms.rs).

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

(Every other row. The numbers are in the usual reduced units.)

## Why it isn't obvious

Atoms in a warm crystal jitter so much that their surroundings look a lot like a liquid. The network sees six
numbers about the nearest neighbours, such as how many stand on opposite sides of the atom, see
[`order.rs`](src/order.rs). It learned from whole crystals and whole liquids at the same density and temperature, so
counting neighbours alone doesn't help.

These are new simulations at other temperatures. Each of the simple rules is a threshold on one number, chosen on the
same data the network learned from:

| Decided by | 0.65 | 0.75 | 0.90 | 1.05 |
|---|---|---|---|---|
| Number of close neighbours | 57.5% | 55.9% | 54.8% | 52.1% |
| Gap after the twelfth neighbour | 71.5% | 69.0% | 63.6% | 61.9% |
| Odd angles | 88.0% | 85.3% | 80.8% | 77.4% |
| Opposite neighbours | 89.6% | 86.0% | 82.2% | 77.7% |
| **Network** | **90.8%** | **89.2%** | **85.4%** | **81.6%** |

It judges single atoms at a single moment. Averaging over time or neighbours, as is common in research, would help
every row of this table.

A law makes sure that an atom with six or fewer close neighbours never counts as part of a crystal.

## A trap we fell into

At a temperature of 1.3, the "crystal" we labelled had melted before we looked. The simulation now checks that atoms are
still near their places before it calls anything a crystal.

## Train it again

```sh
examples/melting/teach.sh
```
