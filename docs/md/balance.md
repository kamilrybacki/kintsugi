# A slow algorithm

Sometimes you already have code that gives the right answer, but it's too slow to run every time. Then it can be the teacher.

[examples/balance](https://github.com/kamilrybacki/nemalite/tree/main/examples/balance) keeps a pole upright on a cart whose motor only knows full left and full right. Shove it, and change who decides:

[It moves on the website](https://kamilrybacki.github.io/nemalite/#balance)

This draws it in your terminal and shoves the pole every two seconds:

```sh
cargo run --release -p balance
```

## The slow way

Try all 1024 ways to push during the next 0.8 seconds and take the best. Then do it again, 50 times a second.

```rust
/// Decisions to look ahead.
const DEPTH: u32 = 10;
/// Steps every one of them lasts in the simulation.
const HOLD: usize = 4;

const LOST: f32 = 1e6;

/// Tries all 1024 ways to push during the next 0.8 seconds.
pub fn push_right(cart: Cart) -> bool {
    cost(cart, true, DEPTH) < cost(cart, false, DEPTH)
}

/// The lowest cost that can still be reached after pushing this way.
fn cost(mut cart: Cart, right: bool, depth: u32) -> f32 {
    let mut cost = 0.0;
    for _ in 0..HOLD {
        cart = cart.pushed(right);
        if !cart.is_up() {
            return LOST * depth as f32;
        }
    }
    cost += (cart.lean / 12.0).powi(2) + (cart.position / 1.2).powi(2);
    cost += 0.1 * (cart.falling / 60.0).powi(2) + 0.1 * cart.speed.powi(2);
    if depth > 1 {
        cost += self::cost(cart, true, depth - 1).min(self::cost(cart, false, depth - 1));
    }
    cost
}
```

## The fast way

```rust
#[nematic_fn(
    behavior = "Decides which way to push a cart so that the pole on it stays up and the cart \
                stays on its track. Returns true to push right and false to push left.",
    eval_suite = [upright, near_the_end],
    always = [catch_a_fall_to_the_right, catch_a_fall_to_the_left]
)]
pub fn push_right(cart: Cart) -> bool;
```

The laws cover the moment when a mistake costs most: when the pole leans far and keeps falling, the cart always goes the way it falls.

```rust
/// A pole that leans far to the right and doesn't come back needs the cart under it.
fn catch_a_fall_to_the_right() -> Law<bool> {
    Law::when(at_least("lean", 12.0))
        .and(at_least("falling", 0.0))
        .returns(true)
}

fn catch_a_fall_to_the_left() -> Law<bool> {
    Law::when(at_most("lean", -12.0))
        .and(at_most("falling", 0.0))
        .returns(false)
}
```

The network learned from 3,607 decisions of the planner and takes up 436 bytes.

## How well it balances

Each number is the share of 100 poles that stay up for a minute while someone shoves them every two seconds. Shoves are in degrees per second.

| Decided by | Up to 40 | Up to 60 | Up to 80 | Time per decision |
|---|---|---|---|---|
| Where the pole leans | 0% | 0% | 0% | 1 ns |
| Weighted sum of all four numbers | 100% | 95% | 34% | 2 ns |
| Planner | 100% | 100% | 84% | 27 µs |
| **Network** | 100% | 99% | 71% | 14 ns |

The weights of the sum were fitted to the same decisions. If the shoves are gentle, use that. The network pays off when they aren't and the planner is too slow.

## Leave out what can't be saved

Some poles fall whatever you do. The planner still answers, but the answer means nothing. With those labels in the training data, one of the laws couldn't be proven. Without them it worked at the first attempt.
