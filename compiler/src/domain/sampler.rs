use std::sync::atomic::{AtomicU64, Ordering};

use kintsugi::FunctionSpec;
use kintsugi::domain::{Feature, FeatureKind};

use super::{EvalFailure, Rng};

/// Draws inputs, in natural units, for a teacher to label.
///
/// Deterministic: the same sequence of calls yields the same inputs. Repeated calls yield new ones.
#[derive(Debug)]
pub struct InputSampler {
    seed: u64,
    calls: AtomicU64,
}

impl InputSampler {
    pub fn seeded(seed: u64) -> Self {
        Self {
            seed,
            calls: AtomicU64::new(0),
        }
    }

    /// Inputs spread evenly over the declared range of every feature.
    pub fn random(&self, spec: &FunctionSpec, count: usize) -> Vec<Vec<f32>> {
        let mut rng = self.rng();
        (0..count)
            .map(|_| {
                spec.inputs
                    .iter()
                    .map(|feature| random_value(feature, &mut rng))
                    .collect()
            })
            .collect()
    }

    /// Inputs close to, but not identical with, those of the given failures.
    pub fn near(
        &self,
        spec: &FunctionSpec,
        failures: &[EvalFailure],
        count: usize,
    ) -> Vec<Vec<f32>> {
        let mut rng = self.rng();
        failures
            .iter()
            .cycle()
            .take(count)
            .map(|failure| {
                spec.inputs
                    .iter()
                    .zip(&failure.input)
                    .map(|(feature, &value)| nearby_value(feature, value, &mut rng))
                    .collect()
            })
            .collect()
    }

    fn rng(&self) -> Rng {
        let call = self.calls.fetch_add(1, Ordering::Relaxed);
        Rng::seeded(self.seed ^ call.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }
}

fn random_value(feature: &Feature, rng: &mut Rng) -> f32 {
    match feature.kind {
        FeatureKind::Flag => f32::from(rng.unit() < 0.5),
        FeatureKind::Range { min, max } => rng.between(min, max),
        FeatureKind::Real => rng.between(-1.0, 1.0),
    }
}

/// Numbers move by up to 5% of their range; a flag occasionally flips.
fn nearby_value(feature: &Feature, value: f32, rng: &mut Rng) -> f32 {
    match feature.kind {
        FeatureKind::Flag if rng.unit() < 0.1 => 1.0 - value,
        FeatureKind::Flag => value,
        FeatureKind::Range { min, max } => {
            let reach = 0.05 * (max - min);
            (value + rng.between(-reach, reach)).clamp(min, max)
        }
        FeatureKind::Real => value + rng.between(-0.1, 0.1),
    }
}
