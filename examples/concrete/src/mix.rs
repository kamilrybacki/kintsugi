//! What goes into concrete, and what a network makes of it.

use nemalite::domain::Activation;
use nemalite::{EvalCase, Feature, FeatureDecode, FeatureEncode, nematic_fn};

/// Compressive strength to reach, in megapascals.
pub const REQUIRED: f32 = 30.0;

/// Kilograms per cubic metre, and the age.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mix {
    pub cement: f32,
    /// Blast furnace slag.
    pub slag: f32,
    pub fly_ash: f32,
    pub water: f32,
    pub superplasticizer: f32,
    pub gravel: f32,
    pub sand: f32,
    pub days: f32,
}

impl FeatureEncode for Mix {
    const FEATURES: &'static [Feature] = &[
        Feature::range("cement", 100.0, 550.0),
        Feature::range("slag", 0.0, 360.0),
        Feature::range("fly_ash", 0.0, 200.0),
        Feature::range("water", 120.0, 250.0),
        Feature::range("superplasticizer", 0.0, 33.0),
        Feature::range("gravel", 800.0, 1150.0),
        Feature::range("sand", 590.0, 1000.0),
        // Concrete hardens quickly at first, then ever more slowly.
        Feature::range("log2_days", 0.0, 9.0),
    ];

    fn write(&self, out: &mut [f32]) {
        out.copy_from_slice(&[
            self.cement,
            self.slag,
            self.fly_ash,
            self.water,
            self.superplasticizer,
            self.gravel,
            self.sand,
            self.days.log2(),
        ]);
    }
}

/// From 0, too weak, to 1, strong enough.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score(pub f32);

impl FeatureEncode for Score {
    const FEATURES: &'static [Feature] = &[Feature::flag("yes")];

    fn write(&self, out: &mut [f32]) {
        out[0] = self.0;
    }
}

impl FeatureDecode for Score {
    const ACTIVATION: Activation = Activation::Sigmoid;

    fn read(out: &[f32]) -> Self {
        Self(out[0])
    }
}

#[nematic_fn(
    behavior = "Whether concrete of this mix and age has a compressive strength of \
                at least 30 megapascals.",
    eval_suite = [clear_cases],
    hidden = 4
)]
pub fn strong_enough(mix: Mix) -> Score;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    Strong,
    Weak,
    /// Too close to call. Crush a sample to find out.
    TestIt,
}

// docs:advice
pub fn advice(mix: Mix) -> Advice {
    // Nobody should rely on concrete this young, whatever the network thinks.
    if mix.days < 3.0 {
        return Advice::Weak;
    }
    match strong_enough(mix).0 {
        0.9.. => Advice::Strong,
        ..=0.1 => Advice::Weak,
        _ => Advice::TestIt,
    }
}
// docs:end

const ORDINARY: Mix = Mix {
    cement: 300.0,
    slag: 0.0,
    fly_ash: 0.0,
    water: 185.0,
    superplasticizer: 0.0,
    gravel: 1000.0,
    sand: 800.0,
    days: 28.0,
};

pub fn clear_cases() -> Vec<EvalCase<Mix, Score>> {
    vec![
        // Plenty of cement, little water, lots of time.
        EvalCase::new(
            Mix {
                cement: 480.0,
                water: 160.0,
                superplasticizer: 8.0,
                days: 90.0,
                ..ORDINARY
            },
            Score(1.0),
        ),
        // Thin and young.
        EvalCase::new(
            Mix {
                cement: 160.0,
                water: 200.0,
                days: 3.0,
                ..ORDINARY
            },
            Score(0.0),
        ),
    ]
}
