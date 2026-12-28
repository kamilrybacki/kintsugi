//! A pole on a cart, a slow algorithm that balances it, and a nematic function that learned from it.

pub mod cart;
pub mod planner;

use nemalite::law::{Law, at_least, at_most};
use nemalite::{EvalCase, nematic_fn};

use cart::Cart;

// docs:declaration
#[nematic_fn(
    behavior = "Decides which way to push a cart so that the pole on it stays up and the cart \
                stays on its track. Returns true to push right and false to push left.",
    eval_suite = [upright, near_the_end],
    always = [catch_a_fall_to_the_right, catch_a_fall_to_the_left]
)]
pub fn push_right(cart: Cart) -> bool;
// docs:end

// docs:laws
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

// docs:end

const fn cart(position: f32, speed: f32, lean: f32, falling: f32) -> Cart {
    Cart {
        position,
        speed,
        lean,
        falling,
    }
}

fn upright() -> Vec<EvalCase<Cart, bool>> {
    vec![
        EvalCase::new(cart(0.0, 0.0, 6.0, 0.0), true),
        EvalCase::new(cart(0.0, 0.0, -6.0, 0.0), false),
        EvalCase::new(cart(0.0, 0.0, 0.0, 60.0), true),
        EvalCase::new(cart(0.0, 0.0, 0.0, -60.0), false),
    ]
}

/// To move left, the cart first has to go right for a moment, so that the pole leans left.
fn near_the_end() -> Vec<EvalCase<Cart, bool>> {
    vec![
        EvalCase::new(cart(1.8, 0.5, 0.0, 0.0), true),
        EvalCase::new(cart(-1.8, -0.5, 0.0, 0.0), false),
    ]
}
