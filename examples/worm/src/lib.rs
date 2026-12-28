//! A worm with one decision to take: go on or turn around. What salt means to it, it learns. What a touch means, it is born
//! with.

pub mod dish;

use nemalite::law::{Law, is};
use nemalite::{EvalCase, nematic_fn};

use dish::Sensed;

// docs:declaration
#[nematic_fn(
    behavior = "Decides whether a worm turns around. It has found food where the salt was, so it \
                goes on while things get saltier.",
    eval_suite = [toward_salt],
    always = [a_touch_turns_it_around]
)]
pub fn turn_when_fed(sensed: Sensed) -> bool;
// docs:end

#[nematic_fn(
    behavior = "Decides whether a worm turns around. It has starved where the salt was, so it \
                goes on while things get less salty.",
    eval_suite = [away_from_salt],
    always = [a_touch_turns_it_around]
)]
pub fn turn_when_starved(sensed: Sensed) -> bool;

// docs:law
/// Whatever it has learned about salt.
fn a_touch_turns_it_around() -> Law<bool> {
    Law::when(is("touched")).returns(true)
}
// docs:end

const fn sensed(salt: f32, change: f32) -> Sensed {
    Sensed {
        salt,
        change,
        touched: false,
    }
}

fn toward_salt() -> Vec<EvalCase<Sensed, bool>> {
    vec![
        EvalCase::new(sensed(40.0, 3.0), false),
        EvalCase::new(sensed(40.0, -3.0), true),
    ]
}

fn away_from_salt() -> Vec<EvalCase<Sensed, bool>> {
    vec![
        EvalCase::new(sensed(40.0, 3.0), true),
        EvalCase::new(sensed(40.0, -3.0), false),
    ]
}
