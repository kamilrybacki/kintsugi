//! The usual cart and pole: 1 kg, a 1 m pole of 100 g, and a motor that only knows full left and
//! full right.

use kintsugi::{Feature, FeatureEncode};

/// The cart may go this far from the middle, in metres.
pub const TRACK: f32 = 2.4;
/// Beyond this angle the pole counts as fallen, in degrees.
pub const FALLEN: f32 = 24.0;
/// Decisions per second.
pub const RATE: f32 = 50.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cart {
    /// Metres from the middle of the track.
    pub position: f32,
    /// Metres per second.
    pub speed: f32,
    /// Angle of the pole in degrees, 0 is upright, positive leans right.
    pub lean: f32,
    /// Degrees per second.
    pub falling: f32,
}

impl FeatureEncode for Cart {
    const FEATURES: &'static [Feature] = &[
        Feature::range("position", -TRACK, TRACK),
        Feature::range("speed", -4.0, 4.0),
        Feature::range("lean", -FALLEN, FALLEN),
        Feature::range("falling", -200.0, 200.0),
    ];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&[self.position, self.speed, self.lean, self.falling]);
    }
}

impl Cart {
    /// The cart 1/50 of a second later.
    #[must_use]
    pub fn pushed(self, right: bool) -> Self {
        const GRAVITY: f32 = 9.8;
        const POLE: f32 = 0.1;
        const TOTAL: f32 = 1.1;
        const HALF_LENGTH: f32 = 0.5;

        let force = if right { 10.0 } else { -10.0 };
        let (sin, cos) = self.lean.to_radians().sin_cos();
        let falling = self.falling.to_radians();
        let push = (force + POLE * HALF_LENGTH * falling * falling * sin) / TOTAL;
        let turn =
            (GRAVITY * sin - cos * push) / (HALF_LENGTH * (4.0 / 3.0 - POLE * cos * cos / TOTAL));
        let gain = push - POLE * HALF_LENGTH * turn * cos / TOTAL;

        let speed = self.speed + gain / RATE;
        let falling = falling + turn / RATE;
        Self {
            position: self.position + speed / RATE,
            speed,
            lean: self.lean + falling.to_degrees() / RATE,
            falling: falling.to_degrees(),
        }
    }

    pub fn is_up(self) -> bool {
        self.position.abs() < TRACK && self.lean.abs() < FALLEN
    }
}
