# A worm

It crawls over a plate with salt on it and has one decision to take, every five seconds: go on or turn around. What salt means
to it, it learns. What a touch at the nose means, it is born with.

```sh
cargo run --release -p worm
```

draws two worms on the same plate. One has found food in salt before, the other has starved in it. Both have 372 bytes of
weights and the same law.

- [`src/dish.rs`](src/dish.rs) is the plate, the salt, the worm and what it senses.
- [`src/lib.rs`](src/lib.rs) declares the two functions.
- [`src/bin/life.rs`](src/bin/life.rs) lets worms crawl about, so that there is something to learn from, and measures them
  afterwards.
- [`teach.sh`](teach.sh) does everything again, in a few seconds.

[The documentation](https://kamilrybacki.github.io/nemalite/#worm) explains it from the beginning.
