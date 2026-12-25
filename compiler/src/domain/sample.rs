use std::fmt;

use kintsugi::domain::{Feature, FeatureKind, FunctionSpec, RawCase};

/// A labelled example in natural units, as a teacher produces it. Untrusted until encoded.
#[derive(Clone, Debug, PartialEq)]
pub struct RawSample {
    pub input: Vec<f32>,
    pub target: Vec<f32>,
}

/// A validated example in network units, ready for training.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedSample {
    pub input: Vec<f32>,
    pub target: Vec<f32>,
}

/// Why some values do not fit the features of a function.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SampleError {
    #[error("expected {expected} {side} values, got {actual}")]
    Arity {
        side: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("{side} `{feature}` is not a finite number")]
    NotFinite {
        side: &'static str,
        feature: &'static str,
    },
    #[error("{side} `{feature}` is a flag and must be 0 or 1, got {value}")]
    NotAFlag {
        side: &'static str,
        feature: &'static str,
        value: f32,
    },
}

impl RawSample {
    pub fn new(input: impl Into<Vec<f32>>, target: impl Into<Vec<f32>>) -> Self {
        Self {
            input: input.into(),
            target: target.into(),
        }
    }

    /// Checks the sample against the schema of `spec` and scales it to network units.
    pub fn encode(&self, spec: &FunctionSpec) -> Result<EncodedSample, SampleError> {
        Ok(EncodedSample {
            input: encode_side("input", spec.inputs, &self.input)?,
            target: encode_side("output", spec.outputs, &self.target)?,
        })
    }
}

impl From<RawCase> for RawSample {
    fn from(case: RawCase) -> Self {
        Self::new(case.input, case.expected)
    }
}

fn encode_side(
    side: &'static str,
    features: &[Feature],
    values: &[f32],
) -> Result<Vec<f32>, SampleError> {
    if features.len() != values.len() {
        return Err(SampleError::Arity {
            side,
            expected: features.len(),
            actual: values.len(),
        });
    }
    features
        .iter()
        .zip(values)
        .map(|(feature, &value)| {
            let feature_name = feature.name;
            if !value.is_finite() {
                Err(SampleError::NotFinite {
                    side,
                    feature: feature_name,
                })
            } else if feature.kind == FeatureKind::Flag && value != 0.0 && value != 1.0 {
                Err(SampleError::NotAFlag {
                    side,
                    feature: feature_name,
                    value,
                })
            } else {
                Ok(feature.normalize(value))
            }
        })
        .collect()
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

/// Read access to feature values by name.
#[derive(Clone, Copy, Debug)]
pub struct FeatureRow<'a> {
    features: &'a [Feature],
    values: &'a [f32],
}

impl<'a> FeatureRow<'a> {
    /// # Panics
    /// If there is not exactly one value per feature.
    pub fn new(features: &'a [Feature], values: &'a [f32]) -> Self {
        assert_eq!(features.len(), values.len(), "one value per feature");
        Self { features, values }
    }

    pub fn values(&self) -> &'a [f32] {
        self.values
    }

    /// # Panics
    /// If there is no feature called `name`.
    pub fn number(&self, name: &str) -> f32 {
        self.features
            .iter()
            .position(|feature| feature.name == name)
            .map(|slot| self.values[slot])
            .unwrap_or_else(|| panic!("no feature called `{name}`"))
    }

    /// # Panics
    /// If there is no feature called `name`.
    pub fn flag(&self, name: &str) -> bool {
        self.number(name) > 0.5
    }
}

/// `name = value` pairs, for people to read.
impl fmt::Display for FeatureRow<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (slot, (feature, value)) in self.features.iter().zip(self.values).enumerate() {
            let separator = if slot == 0 { "" } else { ", " };
            write!(f, "{separator}{} = ", feature.name)?;
            match feature.kind {
                FeatureKind::Flag => write!(f, "{}", *value > 0.5)?,
                FeatureKind::Range { .. } | FeatureKind::Real => write!(f, "{value}")?,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::SAMPLE_SPEC as SPEC;
    use super::*;

    #[test]
    fn encoding_scales_to_network_units() {
        let encoded = RawSample::new([10.0, 1.0], [1.0]).encode(&SPEC).unwrap();
        assert_eq!(encoded.input, [1.0, 1.0]);
        assert_eq!(encoded.target, [1.0]);
    }

    #[test]
    fn encoding_rejects_malformed_teacher_output() {
        let encode = |input: &[f32], target: &[f32]| RawSample::new(input, target).encode(&SPEC);
        assert!(matches!(
            encode(&[1.0], &[1.0]),
            Err(SampleError::Arity { side: "input", .. })
        ));
        assert!(matches!(
            encode(&[1.0, 0.0], &[]),
            Err(SampleError::Arity { side: "output", .. })
        ));
        assert!(matches!(
            encode(&[f32::NAN, 0.0], &[1.0]),
            Err(SampleError::NotFinite {
                feature: "load",
                ..
            })
        ));
        assert!(matches!(
            encode(&[1.0, 0.0], &[0.4]),
            Err(SampleError::NotAFlag {
                feature: "result",
                ..
            })
        ));
    }

    #[test]
    fn rows_are_readable_by_name() {
        let row = FeatureRow::new(SPEC.inputs, &[7.5, 1.0]);
        assert_eq!(row.number("load"), 7.5);
        assert!(row.flag("idle"));
        assert_eq!(row.to_string(), "load = 7.5, idle = true");
    }
}
