//! A pole on a cart, see `examples/balance`. Visitors shove it and choose who keeps it up.

use std::cell::RefCell;
use std::hint::black_box;

use balance::cart::{Cart, FALLEN, RATE, TRACK};
use balance::{planner, push_right};

/// Who decides which way to push.
fn decide(who: u32, cart: Cart) -> bool {
    match who {
        0 => push_right(cart),
        1 => planner::push_right(cart),
        // The rule that everybody thinks of first.
        _ => cart.lean > 0.0,
    }
}

thread_local! {
    static POLE: RefCell<(Cart, [f32; 6])> = const {
        RefCell::new((
            Cart {
                position: 0.0,
                speed: 0.0,
                lean: 0.0,
                falling: 0.0,
            },
            [0.0; 6],
        ))
    };
}

/// Puts the cart into the middle and the pole upright, or nearly.
#[unsafe(no_mangle)]
pub extern "C" fn pole_start(lean: f32) {
    let cart = Cart {
        lean,
        ..Cart::default()
    };
    POLE.with_borrow_mut(|pole| pole.0 = cart);
}

/// In degrees per second, positive to the right.
#[unsafe(no_mangle)]
pub extern "C" fn pole_shove(speed: f32) {
    POLE.with_borrow_mut(|pole| pole.0.falling += speed);
}

/// One decision, and what comes of it: position, speed, lean, falling, whether it pushed right, and
/// whether the pole is still up.
#[unsafe(no_mangle)]
pub extern "C" fn pole_step(who: u32) -> *const f32 {
    POLE.with_borrow_mut(|(cart, report)| {
        let right = decide(who, *cart);
        *cart = cart.pushed(right);
        *report = [
            cart.position,
            cart.speed,
            cart.lean,
            cart.falling,
            f32::from(right),
            f32::from(cart.is_up()),
        ];
        report.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn pole_track() -> f32 {
    TRACK
}

#[unsafe(no_mangle)]
pub extern "C" fn pole_fallen() -> f32 {
    FALLEN
}

#[unsafe(no_mangle)]
pub extern "C" fn pole_rate() -> f32 {
    RATE
}

/// Decides `count` times, for timing.
#[unsafe(no_mangle)]
pub extern "C" fn pole_decide_repeatedly(who: u32, count: u32) -> u32 {
    (0..count)
        .map(|i| {
            let cart = Cart {
                lean: (i % 13) as f32 - 6.0,
                falling: (i % 29) as f32 - 14.0,
                ..Cart::default()
            };
            u32::from(decide(who, black_box(cart)))
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Seconds until the pole falls, at most a minute, with a shove every two seconds.
    fn lasts(who: u32, shove: f32) -> f32 {
        let mut cart = Cart {
            lean: 1.0,
            ..Cart::default()
        };
        for step in 0..3000 {
            if step % 100 == 0 {
                cart.falling += if step % 200 == 0 { shove } else { -shove };
            }
            cart = cart.pushed(decide(who, cart));
            if !cart.is_up() {
                return step as f32 / RATE;
            }
        }
        60.0
    }

    #[test]
    fn only_the_obvious_rule_drops_it() {
        assert_eq!(lasts(0, 40.0), 60.0);
        assert_eq!(lasts(1, 40.0), 60.0);
        assert!(lasts(2, 0.0) < 20.0, "{}", lasts(2, 0.0));
    }
}
