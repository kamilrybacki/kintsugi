/// How the value in one input or output slot is interpreted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FeatureKind {
    /// A boolean stored as `0.0` / `1.0`.
    Flag,
    /// A number with a known range. The network sees it scaled to `[-1, 1]`; values outside the
    /// range are clamped, so the network never extrapolates.
    Range {
        /// Smallest value, in natural units.
        min: f32,
        /// Largest value, in natural units.
        max: f32,
    },
    /// An unbounded number passed through as is. The caller keeps it at roughly unit scale.
    Real,
}

/// One named slot of an input or output vector.
///
/// Names and ranges are what a teacher gets to see, so they should be meaningful to a reader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feature {
    /// How teachers, laws and label files call it.
    pub name: &'static str,
    /// What values it can have.
    pub kind: FeatureKind,
}

impl Feature {
    /// A yes or no.
    pub const fn flag(name: &'static str) -> Self {
        Self {
            name,
            kind: FeatureKind::Flag,
        }
    }

    /// A number between `min` and `max`.
    ///
    /// # Panics
    /// If `min` is not below `max`. In a `const` this is a compile error.
    pub const fn range(name: &'static str, min: f32, max: f32) -> Self {
        assert!(min < max, "a feature range needs min < max");
        Self {
            name,
            kind: FeatureKind::Range { min, max },
        }
    }

    /// A number without a known range.
    pub const fn real(name: &'static str) -> Self {
        Self {
            name,
            kind: FeatureKind::Real,
        }
    }

    /// Natural units to network units. A NaN in a bounded slot becomes the middle of its range.
    #[inline]
    pub fn normalize(&self, value: f32) -> f32 {
        match self.kind {
            FeatureKind::Flag => f32::from(value > 0.5),
            FeatureKind::Range { .. } if value.is_nan() => 0.0,
            FeatureKind::Range { min, max } => {
                (value.clamp(min, max) - min) / (max - min) * 2.0 - 1.0
            }
            FeatureKind::Real => value,
        }
    }

    /// Network units back to natural units. Flags stay raw, i.e. a probability stays a probability.
    #[inline]
    pub fn denormalize(&self, value: f32) -> f32 {
        match self.kind {
            FeatureKind::Range { min, max } => (value + 1.0) / 2.0 * (max - min) + min,
            FeatureKind::Flag | FeatureKind::Real => value,
        }
    }
}

/// Feature names, numbered if they are not unique, as with plain arrays.
pub fn feature_names(features: &[Feature]) -> Vec<String> {
    let is_unique = |feature: &Feature| {
        let same = features.iter().filter(|other| other.name == feature.name);
        same.count() == 1
    };
    features
        .iter()
        .enumerate()
        .map(|(index, feature)| {
            if is_unique(feature) {
                feature.name.to_owned()
            } else {
                format!("{}_{}", feature.name, index + 1)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_scale_to_unit_interval_and_back() {
        let feature = Feature::range("users", 0.0, 200.0);
        assert_eq!(feature.normalize(0.0), -1.0);
        assert_eq!(feature.normalize(100.0), 0.0);
        assert_eq!(feature.normalize(200.0), 1.0);
        assert_eq!(feature.denormalize(feature.normalize(50.0)), 50.0);
    }

    #[test]
    fn out_of_range_and_nan_inputs_stay_bounded() {
        let feature = Feature::range("users", 0.0, 200.0);
        assert_eq!(feature.normalize(1e9), 1.0);
        assert_eq!(feature.normalize(f32::NEG_INFINITY), -1.0);
        assert_eq!(feature.normalize(f32::NAN), 0.0);
    }

    #[test]
    fn flags_are_binary() {
        let feature = Feature::flag("is_billing");
        assert_eq!(feature.normalize(1.0), 1.0);
        assert_eq!(feature.normalize(0.0), 0.0);
        assert_eq!(feature.denormalize(0.7), 0.7);
    }
}
