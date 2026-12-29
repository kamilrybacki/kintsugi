//! The function visitors teach.

use nemalite::domain::Activation;
use nemalite::law::{Law, at_least, at_most};
use nemalite::{EvalCase, Feature, FeatureDecode, FeatureEncode, FunctionSpec};

pub const HIDDEN: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct Water {
    /// In degrees Celsius.
    pub temperature: f32,
    /// In millibar.
    pub pressure: f32,
}

impl Water {
    const TEMPERATURE: (f32, f32) = (-50.0, 150.0);
    /// From 1 mbar to 10 bar, as powers of ten.
    const PRESSURE: (f32, f32) = (0.0, 4.0);

    /// Water at a position on the map, both from 0 to 1.
    pub fn at(x: f32, y: f32) -> Self {
        let place = |(min, max): (f32, f32), share: f32| min + share * (max - min);
        Self {
            temperature: place(Self::TEMPERATURE, x),
            pressure: 10_f32.powf(place(Self::PRESSURE, y)),
        }
    }
}

impl FeatureEncode for Water {
    const FEATURES: &'static [Feature] = &[
        Feature::range("temperature", Self::TEMPERATURE.0, Self::TEMPERATURE.1),
        Feature::range("pressure_log10", Self::PRESSURE.0, Self::PRESSURE.1),
    ];

    fn write(&self, out: &mut [f32]) {
        out[0] = self.temperature;
        // Logarithms differ between platforms in the last digit. Rounded, they don't.
        out[1] = (self.pressure.log10() * 1000.0).round() / 1000.0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Solid,
    Liquid,
    Gas,
}

impl Phase {
    pub const ALL: [Self; 3] = [Self::Solid, Self::Liquid, Self::Gas];
}

impl FeatureEncode for Phase {
    const FEATURES: &'static [Feature] = &[
        Feature::flag("solid"),
        Feature::flag("liquid"),
        Feature::flag("gas"),
    ];

    fn write(&self, out: &mut [f32]) {
        for (slot, phase) in out.iter_mut().zip(Self::ALL) {
            *slot = f32::from(*self == phase);
        }
    }
}

impl FeatureDecode for Phase {
    const ACTIVATION: Activation = Activation::Sigmoid;

    fn read(out: &[f32]) -> Self {
        let likelier = |best, next| if out[next] > out[best] { next } else { best };
        Self::ALL[(1..3).fold(0, likelier)]
    }
}

/// The law behind the switch on the page. Below its triple point, at 0.01 °C and 6.1 mbar, water is
/// never liquid.
pub fn below_the_triple_point() -> Law<Phase> {
    Law::when(at_least("temperature", 0.01))
        .and(at_most("pressure_log10", 0.785))
        .returns(Phase::Gas)
}

/// The seed of the training comes from the declaration. These read the same as the one in the code
/// the page hands out, so both end up with the same weights.
mod without_law {
    use super::{EvalCase, Phase, Water};

    #[nemalite::nematic_fn(
        behavior = "Says whether water is solid, liquid or gas.",
        eval_suite = [measured]
    )]
    pub fn phase(water: Water) -> Phase;

    fn measured() -> Vec<EvalCase<Water, Phase>> {
        Vec::new()
    }
}

mod with_law {
    use super::{EvalCase, Phase, Water, below_the_triple_point};

    #[nemalite::nematic_fn(
        behavior = "Says whether water is solid, liquid or gas.",
        eval_suite = [measured],
        always = [below_the_triple_point]
    )]
    pub fn phase(water: Water) -> Phase;

    fn measured() -> Vec<EvalCase<Water, Phase>> {
        Vec::new()
    }
}

pub fn spec(has_law: bool) -> FunctionSpec {
    if has_law {
        with_law::phase::unfreeze().task().spec
    } else {
        without_law::phase::unfreeze().task().spec
    }
}
