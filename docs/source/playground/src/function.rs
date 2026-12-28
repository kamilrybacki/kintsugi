//! The function visitors teach.

use nemalite::law::{Law, at_least};
use nemalite::{EvalCase, Feature, FeatureEncode, FunctionSpec};

pub const HIDDEN: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct Rack {
    /// In percent.
    pub load: f32,
    /// In degrees Celsius.
    pub temperature: f32,
}

impl Rack {
    const LOAD: (f32, f32) = (0.0, 100.0);
    const TEMPERATURE: (f32, f32) = (20.0, 100.0);

    /// The rack at a position on the map, both from 0 to 1.
    pub fn at(x: f32, y: f32) -> Self {
        let place = |(min, max): (f32, f32), share: f32| min + share * (max - min);
        Self {
            load: place(Self::LOAD, x),
            temperature: place(Self::TEMPERATURE, y),
        }
    }
}

impl FeatureEncode for Rack {
    const FEATURES: &'static [Feature] = &[
        Feature::range("load", Self::LOAD.0, Self::LOAD.1),
        Feature::range("temperature", Self::TEMPERATURE.0, Self::TEMPERATURE.1),
    ];

    fn write(&self, out: &mut [f32]) {
        out[0] = self.load;
        out[1] = self.temperature;
    }
}

/// The rule behind the switch on the page.
pub fn too_hot(limit: f32) -> Law<bool> {
    Law::when(at_least("temperature", limit)).returns(true)
}

/// The seed of the training comes from the declaration. These read the same as the one in the code
/// the page hands out, so both end up with the same weights.
mod without_rule {
    use super::{EvalCase, Rack};

    #[nemalite::nematic_fn(
        behavior = "Decides whether the rack fan should run.",
        eval_suite = [my_labels]
    )]
    pub fn fan_on(rack: Rack) -> bool;

    fn my_labels() -> Vec<EvalCase<Rack, bool>> {
        Vec::new()
    }
}

mod with_rule {
    use super::{EvalCase, Law, Rack};

    #[nemalite::nematic_fn(
        behavior = "Decides whether the rack fan should run.",
        eval_suite = [my_labels],
        always = [on_when_too_hot]
    )]
    pub fn fan_on(rack: Rack) -> bool;

    fn my_labels() -> Vec<EvalCase<Rack, bool>> {
        Vec::new()
    }

    fn on_when_too_hot() -> Law<bool> {
        super::too_hot(85.0)
    }
}

pub fn spec(has_rule: bool) -> FunctionSpec {
    if has_rule {
        with_rule::fan_on::unfreeze().task().spec
    } else {
        without_rule::fan_on::unfreeze().task().spec
    }
}
