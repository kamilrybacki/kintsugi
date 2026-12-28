//! A worm on a round plate with salt around one spot. All lengths are in millimetres.
//!
//! The numbers are those of *C. elegans*: about 1 mm long, 0.2 mm per second, on a plate of 9 cm.

use nemalite::{Feature, FeatureEncode};

pub const RADIUS: f32 = 45.0;
/// How far the worm crawls between two decisions, which takes five seconds.
const STEP: f32 = 1.0;
/// An hour.
pub const HOUR: usize = 720;

// docs:sensed
/// All that the worm knows at the moment of a decision.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sensed {
    /// Salt at the nose, in millimoles per litre.
    pub salt: f32,
    /// How much more or less that is than five seconds ago.
    pub change: f32,
    /// Something is in the way.
    pub touched: bool,
}

impl FeatureEncode for Sensed {
    const FEATURES: &'static [Feature] = &[
        Feature::range("salt", 0.0, 100.0),
        Feature::range("change", -5.0, 5.0),
        Feature::flag("touched"),
    ];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&[self.salt, self.change, f32::from(self.touched)]);
    }
}
// docs:end

/// Reproducible random numbers (SplitMix64).
#[derive(Clone, Debug)]
pub struct Chance(pub u64);

impl Chance {
    /// From 0 to 1.
    pub fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (mixed ^ (mixed >> 31)) as u32 as f32 / u32::MAX as f32
    }

    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }
}

type Point = [f32; 2];

fn distance(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Where the salt is, and where crumbs of agar are in the way.
#[derive(Clone, Debug)]
pub struct Dish {
    pub salt: Point,
    pub crumbs: Vec<(Point, f32)>,
}

impl Dish {
    pub fn random(chance: &mut Chance) -> Self {
        let mut place = |far: f32| {
            let (angle, distance) = (
                chance.between(0.0, std::f32::consts::TAU),
                far * chance.unit().sqrt(),
            );
            [distance * angle.cos(), distance * angle.sin()]
        };
        let salt = place(28.0);
        let crumbs = (0..6)
            .map(|size| (place(40.0), 2.0 + 0.5 * size as f32))
            .collect();
        Self { salt, crumbs }
    }

    /// Millimoles per litre.
    pub fn salt_at(&self, place: Point) -> f32 {
        let far = distance(place, self.salt) / 16.0;
        100.0 * (-0.5 * far * far).exp()
    }

    fn is_free(&self, place: Point) -> bool {
        let clear = |(crumb, size): &(Point, f32)| distance(place, *crumb) > *size;
        distance(place, [0.0, 0.0]) < RADIUS && self.crumbs.iter().all(clear)
    }
}

#[derive(Clone, Debug)]
pub struct Worm {
    pub place: Point,
    heading: f32,
    pub sensed: Sensed,
}

impl Worm {
    pub fn new(dish: &Dish, chance: &mut Chance) -> Self {
        let place = loop {
            let place = [
                chance.between(-RADIUS, RADIUS),
                chance.between(-RADIUS, RADIUS),
            ];
            if dish.is_free(place) {
                break place;
            }
        };
        let sensed = Sensed {
            salt: dish.salt_at(place),
            ..Sensed::default()
        };
        Self {
            place,
            heading: chance.between(0.0, std::f32::consts::TAU),
            sensed,
        }
    }

    /// Five seconds later. A worm can't choose where it ends up when it turns around: it backs up, curls and leaves in any
    /// direction.
    pub fn crawl(&mut self, dish: &Dish, turn: bool, chance: &mut Chance) {
        self.heading += if turn {
            chance.between(0.0, std::f32::consts::TAU)
        } else {
            chance.between(-0.5, 0.5)
        };
        let ahead = [
            self.place[0] + STEP * self.heading.cos(),
            self.place[1] + STEP * self.heading.sin(),
        ];
        let touched = !dish.is_free(ahead);
        if !touched {
            self.place = ahead;
        }
        let salt = dish.salt_at(self.place);
        self.sensed = Sensed {
            salt,
            change: salt - self.sensed.salt,
            touched,
        };
    }
}
