# Balance

Keeps a pole upright on a cart. A slow algorithm showed a network of 436 bytes how, and the network now does it about
900 times faster.

```sh
cargo run --release -p balance
```

This draws the cart in your terminal and shoves the pole every two seconds.

## Who balances how well

The cart has a motor that only knows full left and full right, and 2.4 m of track on either side. The
[planner](src/planner.rs) tries all 1024 ways to push during the next 0.8 seconds, 50 times a second. The network
learned from 3607 of its decisions.

Each number is the share of 100 poles that stay up for a minute while someone shoves them every two seconds:

| Decided by | up to 40°/s | up to 60°/s | up to 80°/s | Time per decision |
|---|---|---|---|---|
| Where the pole leans | 0% | 0% | 0% | 2 ns |
| Where it leans and how fast it falls | 0% | 0% | 0% | 2 ns |
| Weighted sum of all four numbers | 100% | 95% | 34% | 2 ns |
| Planner | 100% | 100% | 84% | 27 µs |
| **Network** | 100% | 99% | 71% | 30 ns |

The weights of the sum were fitted to the same decisions. For gentle shoves it's all you need. Times are from a 2-core
cloud machine.

Two laws make sure that when the pole leans more than 12° and keeps falling, the cart always goes the way it falls.

## A trap we fell into

Some situations are lost whatever you do. The planner still gives an answer for them, but it means nothing, and with
those labels one of the laws couldn't be proven. Now `race` leaves them out.

## Train it again

```sh
examples/balance/teach.sh
```
