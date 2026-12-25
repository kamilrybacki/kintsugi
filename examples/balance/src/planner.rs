//! Finds a good push by trying out what would happen. Thorough, and slow.

use crate::cart::Cart;

// docs:planner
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
// docs:end

/// Whether some way to push keeps the pole up. If there is none, any answer is as good as another.
pub fn can_save(cart: Cart) -> bool {
    cost(cart, true, DEPTH).min(cost(cart, false, DEPTH)) < LOST
}
